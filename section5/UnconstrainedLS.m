function [Yk, res] = UnconstrainedLS(Hk, L)
% UNCONSTRAINEDLS Solves the unconstrained problem (18) from the article:
%   min_Y ||Hk*Y*E' + E*Y*Hk' + M||_F,   M = [L*L' 0; 0 0].
%   [Yk,res] = UnconstrainedLS(Hk,L) applies preconditioned CG to the
%   normal equations (19) and returns the minimizer and residual norm.

[m, k] = size(Hk);
q = size(L, 1);

% Residual of X_k = V_k*Y*V_k' in the basis V_{k+1}:
% E is the identity with extra zero rows (V_k = V_{k+1}*E),
% M is the right-hand side b*b'
E = eye(m, k);
M = zeros(m);
M(1:q, 1:q) = L * L';

% Matrices from the normal equations (19):
% G*Y + Y*G + H*Y*H + H'*Y*H' + D = 0
G = Hk' * Hk;
H = Hk(1:k, :);
D = Hk' * M * E + E' * M * Hk;

% Preconditioner: solve only G*Z + Z*G = R, which is cheap
% when we know the eigenvalues and eigenvectors of G
[U, S] = eig(0.5 * (G + G'));
s = diag(S);
S2 = s + s';

afun = @(Y) G * Y + Y * G + H * Y * H + H' * Y * H';
prec = @(R) U * ((U' * R * U) ./ S2) * U';

% Preconditioned CG. The unknown is a k x k matrix instead of a vector,
% so the inner product of R and Z is sum(sum(R .* Z))
Yk = zeros(k);
R = -D;
Z = prec(R);
P = Z;
rz = sum(sum(R .* Z));

for it = 1:1000
    AP = afun(P);
    alpha = rz / sum(sum(P .* AP));
    Yk = Yk + alpha * P;
    R = R - alpha * AP;
    if norm(R, 'fro') <= 1e-13 * norm(D, 'fro')
        break;
    end
    Z = prec(R);
    rz_new = sum(sum(R .* Z));
    P = Z + rz_new / rz * P;
    rz = rz_new;
end

% Remove small nonsymmetry caused by rounding errors
Yk = 0.5 * (Yk + Yk');
res = norm(Hk * Yk * E' + E * Yk * Hk' + M, 'fro');
end
