clear; clc; close all;

%% 1. Setup (Example 3)
n = 100;
tol = 1e-6;
maxit = 100;

d = [0.001, 2:n]';
[Q, ~] = qr(randn(n));
A = Q * diag(d) * Q';
A = (A + A') / 2;

b = ones(n, 1) / sqrt(n);

% Operator A_cal * vec(V) = vec(A*V + V*A)
applyA = @(v) reshape(A * reshape(v, n, n) + reshape(v, n, n) * A, [], 1);

% Exact solution, its norm
bt = Q' * b;
X_exact = Q * ((bt * bt') ./ (d + d')) * Q';
x_exact = X_exact(:);
norm_x_A = sqrt(x_exact' * applyA(x_exact));

%% 2. CG method
rhs = reshape(b * b', [], 1);
norm_rhs = norm(rhs);

Q_cg = zeros(n^2, maxit + 1);
H_cg = zeros(maxit + 1, maxit);
Q_cg(:, 1) = rhs / norm_rhs;

err_cg = zeros(maxit, 1);
ritz_cg_min = zeros(maxit, 1);
ritz_cg_max = zeros(maxit, 1);

k_cg = maxit;
for k = 1:maxit
    w = applyA(Q_cg(:, k));
    for pass = 1:2
        h = Q_cg(:, 1:k)' * w;
        H_cg(1:k, k) = H_cg(1:k, k) + h;
        w = w - Q_cg(:, 1:k) * h;
    end
    beta = norm(w);
    H_cg(k + 1, k) = beta;
    if beta > 1e-14
        Q_cg(:, k + 1) = w / beta;
    end
    
    % Projected matrix Q_k^T * A_cal * Q_k and its Ritz values
    Tk = H_cg(1:k, 1:k);
    Tk = (Tk + Tk') / 2;
    ev = eig(Tk);
    ritz_cg_min(k) = min(ev);
    ritz_cg_max(k) = max(ev);
    
    % k-th CG solution
    e1 = zeros(k, 1);
    e1(1) = norm_rhs;
    xk = Q_cg(:, 1:k) * (Tk \ e1);
    
    % Relative error in energetic norm
    e = x_exact - xk;
    err_cg(k) = sqrt(max(0, e' * applyA(e))) / norm_x_A;
    
    if err_cg(k) <= tol
        k_cg = k;
        break;
    end
end

err_cg = err_cg(1:k_cg);
ritz_cg_min = ritz_cg_min(1:k_cg);
ritz_cg_max = ritz_cg_max(1:k_cg);

%% 3. Galerkin method and Ritz values V_k^T * A * V_k
V = zeros(n, k_cg + 1);
H_G = zeros(k_cg + 1, k_cg);
V(:, 1) = b;

err_G = zeros(k_cg, 1);
ritz_G_min = zeros(k_cg, 1);
ritz_G_max = zeros(k_cg, 1);

k_G = k_cg;
converged_G = false;

for k = 1:k_cg
    w = A * V(:, k);
    for pass = 1:2
        h = V(:, 1:k)' * w;
        H_G(1:k, k) = H_G(1:k, k) + h;
        w = w - V(:, 1:k) * h;
    end
    beta = norm(w);
    H_G(k + 1, k) = beta;
    if k < n && beta > 1e-14
        V(:, k + 1) = w / beta;
    end
    
    % Ritz values of V_k^T * A * V_k
    Hk = H_G(1:k, 1:k);
    Hk = (Hk + Hk') / 2;
    [U, Lam] = eig(Hk);
    lam = diag(Lam);
    ritz_G_min(k) = min(lam);
    ritz_G_max(k) = max(lam);
    
    % If under tolerance, stop saving error
    if ~converged_G
        c = U(1, :)';
        Yk = U * ((c * c') ./ (lam + lam')) * U';
        Xk = V(:, 1:k) * Yk * V(:, 1:k)';
        e = x_exact - Xk(:);
        err_G(k) = sqrt(max(0, e' * applyA(e))) / norm_x_A;
        if err_G(k) <= tol
            k_G = k;
            converged_G = true;
        end
    end
end

err_G = err_G(1:k_G);

%% 4. Plotting
% Left: relative error in energetic norm
subplot(1, 2, 1);
semilogy(1:k_G, err_G, '-rs');
hold on;
semilogy(1:k_cg, err_cg, '-bo');


xlabel('k');
ylabel('Relative Error (S-norm)');
legend({'Galerkin', 'CG'});

% Right: convergence of Ritz valzes
subplot(1, 2, 2);
x_ref = [1, k_cg];
semilogy(x_ref, [1e-3, 1e-3], '--k', ...
         x_ref, [2e-3, 2e-3], '--k', ...
         x_ref, [100, 100],   '--k', ...
         x_ref, [200, 200],   '--k', 'HandleVisibility', 'off');
hold on;

hG  = semilogy(1:k_cg, ritz_G_min,  'rs');
semilogy(1:k_cg, ritz_G_max,  'rs');
hCG = semilogy(1:k_cg, ritz_cg_min, 'bo');
semilogy(1:k_cg, ritz_cg_max, 'bo');


xlabel('k - nb of iterations');
ylabel('Ritz values');
legend([hG, hCG], {'Galerkin', 'CG'});
