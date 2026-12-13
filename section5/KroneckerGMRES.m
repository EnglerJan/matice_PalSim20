function [X, res_hist, Xk_hist] = KroneckerGMRES(A, B, tol, maxit)
% KRONECKERGMRES Solves A*X + X*A' + B*B' = 0 by vectorized GMRES.
%   [X,res_hist,Xk_hist] = KroneckerGMRES(A,B,tol,maxit) applies unrestarted
%   GMRES to the Kronecker system and returns the solution and histories.

[n, ~] = size(B);
if ~isequal(size(A), [n n])
    error('A must be square and have the same number of rows as B.');
end

if nargin < 3 || isempty(tol),   tol = 1e-12; end
if nargin < 4 || isempty(maxit), maxit = n^2; end

F = -(B * B');
rhs = F(:);
rhs_norm = norm(rhs, 2);

if rhs_norm == 0
    X = zeros(n);
    res_hist = 0;
    Xk_hist = {X};
    return;
end

% Matrix-free Kronecker sum matvec: y = vec(A*X + X*A')
afun = @(x) reshape(A * reshape(x, n, n) + reshape(x, n, n) * A', [], 1);

if nargout >= 3
    [xk, res_hist, Xk_hist] = reorth_gmres(afun, rhs, rhs_norm, n, tol, maxit, true);
else
    [xk, res_hist] = reorth_gmres(afun, rhs, rhs_norm, n, tol, maxit, false);
end

X = reshape(xk, n, n);
X = 0.5 * (X + X');
end

function [xk, res_hist, Xk_hist] = reorth_gmres(afun, rhs, rhs_norm, n, tol, maxit, keep_hist)
N = n^2;
m_max = min(maxit, N);
V_kr = zeros(N, m_max + 1);
H_kr = zeros(m_max + 1, m_max);

V_kr(:, 1) = rhs / rhs_norm;
res_hist = zeros(m_max + 1, 1);
res_hist(1) = rhs_norm;

if keep_hist
    Xk_hist = cell(m_max + 1, 1);
    Xk_hist{1} = zeros(n);
else
    Xk_hist = {};
end

k_done = 0;
y_k = zeros(0, 1);

for k = 1:m_max
    w = afun(V_kr(:, k));

    % Two-pass reorthogonalized Arnoldi
    for pass = 1:2
        for j = 1:k
            hij = V_kr(:, j)' * w;
            H_kr(j, k) = H_kr(j, k) + hij;
            w = w - V_kr(:, j) * hij;
        end
    end

    beta = norm(w, 2);
    H_kr(k + 1, k) = beta;
    if beta > 0
        V_kr(:, k + 1) = w / beta;
    end

    e1 = [rhs_norm; zeros(k, 1)];
    y_k = H_kr(1:(k + 1), 1:k) \ e1;
    res_hist(k + 1) = norm(e1 - H_kr(1:(k + 1), 1:k) * y_k, 2);
    k_done = k;

    if keep_hist
        Xk = reshape(V_kr(:, 1:k) * y_k, n, n);
        Xk_hist{k + 1} = 0.5 * (Xk + Xk');
    end

    if res_hist(k + 1) / rhs_norm <= tol || beta == 0
        break;
    end
end

res_hist = res_hist(1:(k_done + 1));
if keep_hist
    Xk_hist = Xk_hist(1:(k_done + 1));
end

if k_done == 0
    xk = zeros(N, 1);
else
    xk = V_kr(:, 1:k_done) * y_k;
end
end