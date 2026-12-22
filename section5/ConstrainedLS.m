function [Yk, res] = ConstrainedLS(Hk, L, Y0, maxit)
% CONSTRAINEDLS Solves the constrained problem (20) from the article:
%   min_{Y <= 0} ||Hk*Y*E' + E*Y*Hk' + M||_F,   M = [L*L' 0; 0 0].
%   [Yk,res] = ConstrainedLS(Hk,L,Y0,maxit) starts from Y0 and repeats
%   a gradient step and a projection onto Y <= 0.
%   The article uses Yalmip + SeDuMi here, this needs no extra software.

[m, k] = size(Hk);
q = size(L, 1);

% Residual of X_k = V_k*Y*V_k' in the basis V_{k+1}:
% E is the identity with extra zero rows (V_k = V_{k+1}*E),
% M is the right-hand side b*b'
E = eye(m, k);
M = zeros(m);
M(1:q, 1:q) = L * L';

% Hk is badly conditioned and the plain gradient method is too slow.
% We solve for Z, where Y = W*Z*W and W = (Hk'*Hk)^(-1/4).
% This is better conditioned, and Y <= 0 holds exactly when Z <= 0.
G = Hk' * Hk;
[U, S] = eig(0.5 * (G + G'));
s = diag(S);
W    = U * diag(s.^(-1/4)) * U';
Winv = U * diag(s.^( 1/4)) * U';
HW = Hk * W;
EW = E * W;

% Step length 1/Lip, where Lip bounds the Lipschitz constant of the gradient
c = sqrt(max(s) / min(s));       % Condition number of Hk
step = 1 / (2 * (c + 1 / c));

Z = projectNSD(Winv * Y0 * Winv);
P = Z;
t = 1;

for it = 1:maxit
    % Gradient step for 0.5*||R||_F^2, then projection onto Z <= 0
    R = HW * P * EW';
    R = R + R' + M;
    grad = HW' * R * EW;
    grad = grad + grad';
    Znew = projectNSD(P - step * grad);

    % Nesterov acceleration: start the next step a bit further in the
    % last direction. Restart it when it goes against the gradient step.
    if sum(sum((P - Znew) .* (Znew - Z))) > 0
        t = 1;
    end
    tnew = (1 + sqrt(1 + 4 * t^2)) / 2;
    P = Znew + (t - 1) / tnew * (Znew - Z);
    Z = Znew;
    t = tnew;
end

% Back to the original variable
Yk = W * Z * W;
Yk = 0.5 * (Yk + Yk');
res = norm(Hk * Yk * E' + E * Yk * Hk' + M, 'fro');
end

function Y = projectNSD(Y)
% Closest matrix with eigenvalues <= 0: positive ones are replaced by zero
[U, D] = eig(0.5 * (Y + Y'));
Y = U * min(D, 0) * U';
end
