function [V, H, res_hist, Xk_hist, dim_hist] = PetrovGelerk(A, B, tol)
% PETROVGELERK Solves A*X + X*A' + B*B' = 0 by a Krylov
%   Petrov-Galerkin method.
%   [V,H,res_hist,Xk_hist,dim_hist] = PetrovGelerk(A,B,tol) returns the
%   orthonormal basis, Arnoldi coefficients, residuals, iterates, and dimensions.

[n, ~] = size(B);
if ~isequal(size(A), [n n])
    error('A must be square and have the same number of rows as B.');
end

rhs_norm = norm(B * B', 'fro');

% Orthonormalize B and remove dependent columns.
[Q, R] = qr(B, 0); %Use economical QR decompotition, It is crutial to make the search space small
if isempty(R)
    r = 0;
else
    tolB = max(size(B)) * eps(norm(R, 'fro'));
    r = sum(abs(diag(R)) > tolB);
end
V = Q(:, 1:r);
L = R(1:r, :); % Factor from B = V_1 * L

H = zeros(n, 0);
res_hist = [];
Xk_hist = {};
dim_hist = [];

alive = size(V, 2);
k = 1;
cycle = 1;
cycleEnd = size(V, 2);
addedThisCycle = 0;
tolA = eps(class(A)) * norm(A, 'fro');

while alive > 0
    w = A * V(:, k);

    % Project onto the current basis and reorthogonalize.
    h = V' * w;
    w = w - V * h;
    correction = V' * w;
    h = h + correction;
    w = w - V * correction;

    beta = norm(w);

    % Store projection coefficients, including when beta is zero.
    H(1:size(V, 2), k) = h;

    if beta > tolA
        H(size(V, 2) + 1, k) = beta;
        V(:, end + 1) = w / beta;
        alive = alive + 1;
        addedThisCycle = addedThisCycle + 1;
    end

    alive = alive - 1;

    if k == cycleEnd
        fprintf('Cycle %d complete: added %d columns.\n', ...
                cycle, addedThisCycle);

        m = size(V, 2);
        Hk = full(H(1:m, 1:k));

        % Abstract projected least-squares minimizer
        Yk = solveProjectedLyapunovLS(Hk, L);

        residuum = lyapunovResidualNorm(Hk, L, Yk);
        res_hist(cycle, 1) = residuum; 

        Vk = V(:, 1:k);
        Xk = Vk * Yk * Vk';
        Xk = 0.5 * (Xk + Xk');
        Xk_hist{cycle, 1} = Xk; 
        dim_hist(cycle, 1) = k; 

        cycle = cycle + 1;
        cycleEnd = size(V, 2);
        addedThisCycle = 0;

        if rhs_norm == 0 || residuum / rhs_norm < tol
            break;
        end
    end

    k = k + 1;
end
end

function Yk = solveProjectedLyapunovLS(Hk, L)
% Abstract projected Petrov-Galerkin minimizer:
%   min_{Yk} ||Hk*Yk*E' + E*Yk*Hk' + Eb*(L*L')*Eb'||_F
% Replace the body of this function to benchmark different LS solvers.

[m, k] = size(Hk);
E  = [eye(k); zeros(m - k, k)];
Eb = [eye(size(L, 1)); zeros(m - size(L, 1), size(L, 1))];
C  = -Eb * (L * L') * Eb';

L_mat = kron(E, Hk) + kron(Hk, E);
y_vec = lsqminnorm(L_mat, C(:));
Yk = reshape(y_vec, k, k);
Yk = 0.5 * (Yk + Yk');
end

function residualNorm = lyapunovResidualNorm(Hk, L, Yk)
Yk = (Yk + Yk') * 0.5;
k = size(Yk, 1);
[m, ~] = size(Hk);
E = [eye(k); zeros(m - k, k)];
Eb = [eye(size(L, 1)); zeros(m - size(L, 1), size(L, 1))];

R = Hk * Yk * E' + E * Yk * Hk' + Eb * (L * L') * Eb';
residualNorm = norm(R, 'fro');
end