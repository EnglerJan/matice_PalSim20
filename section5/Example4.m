clear; clc; close all;

% Example 4: A*X + X*A' + b*b' = 0
% The exact X has only eigenvalues <= 0. We look for X_k = V_k*Y_k*V_k' and
% compare Y_k with the smallest residual (it may have positive eigenvalues)
% and Y_k with the smallest residual under the constraint Y_k <= 0.

rng(2020);                       % The same random data in every run
n = 1000;
eigenvalues = logspace(0, 2, n); % Log-spaced in [1, 100]

Q = randn(n);
A = Q * diag(eigenvalues) / Q;   % Nonsymmetric antistable A
b = randn(n, 1);
b = b / norm(b);

tol = 1e-6;
maxit = 100;

V = b;                           % Basis of K_k(A, b)
H = [];                          % Arnoldi coefficients, A*V_k = V_{k+1}*H
L = 1;                           % b = V(:,1) * L

for k = 1:maxit
    % Arnoldi step, orthogonalized twice because of rounding errors
    w = A * V(:, k);
    h = V' * w;
    w = w - V * h;
    correction = V' * w;
    h = h + correction;
    w = w - V * correction;
    H(1:k, k) = h;
    H(k + 1, k) = norm(w);
    V(:, k + 1) = w / norm(w);

    % Unconstrained problem (18) and constrained problem (20),
    % the constrained solver starts from Yuncon
    [Yuncon, res_uncon(k)] = UnconstrainedLS(H, L);
    [Yconst, res_const(k)] = ConstrainedLS(H, L, Yuncon, 3000);

    % Positive eigenvalues of Yuncon are not correct, save their range
    ev = eig(Yuncon);
    pos = ev(ev > 0);
    n_pos(k) = numel(pos);
    if n_pos(k) > 0
        pos_min(k) = min(pos);
        pos_max(k) = max(pos);
    end
    const_max(k) = max(eig(Yconst)); % Should be zero up to rounding

    fprintf('k = %2d  uncon %.3e  const %.3e  positive eig. %d\n', ...
            k, res_uncon(k), res_const(k), n_pos(k));

    if res_uncon(k) < tol && res_const(k) < tol
        break;
    end
end

fprintf('Largest eigenvalue of Yconst over all k: %.1e\n', max(const_max));
fprintf('Largest difference of residuals: %.2f %%\n', ...
        100 * max(res_const ./ res_uncon - 1));

% Plot 1: Positive eigenvalues of Yuncon (Fig. 4 in the article)
% One vertical line per iteration, from the smallest to the largest one
figure('Name', 'Example 4: positive eigenvalues', 'Color', 'w');
for j = find(n_pos > 0)
    semilogy([j j], [pos_min(j) pos_max(j)], 'b.-'); hold on;
end
grid on;
xlabel('Iterations');
ylabel('Positive eigenvalues of Y_k^{uncon}');

% Plot 2: Residuals of both variants
figure('Name', 'Example 4: residuals', 'Color', 'w');
semilogy(1:k, res_uncon, '-', 'LineWidth', 1.6); hold on;
semilogy(1:k, res_const, '--', 'LineWidth', 1.6);
yline(tol, ':');
grid on;
xlabel('Iterations');
ylabel('Relative Residual ||R_k||_F / ||R_0||_F');
legend('Unconstrained (18)', 'Constrained Y \leq 0 (20)', 'Location', 'southwest');
