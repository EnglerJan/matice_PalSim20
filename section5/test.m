clear; clc; close all;

% Problem setup (matching Example 4 structure)
n = 200;                          % Matrix size
eigenvalues = logspace(0, 2, n); % Log-spaced in [1, 100]

Q = randn(n);
A = Q \ diag(eigenvalues) * Q;   % Nonsymmetric antistable A

[Q_b, ~] = qr(randn(n));
q = 1;                           % Rank of RHS (q << n)
B = Q_b(:, 1:q) * randn(q);

tol = 1e-2;

% 1. Matrix Petrov-Galerkin on K_k(A, B)
tic;
[V_pg, ~, res_pg_cycles, Xk_pg, dim_pg_cycles] = PetrovGelerk(A, B, tol);
GelerkinTime = toc;

% 2. Vectorized Kronecker GMRES in R^{n^2}
tic;
[~, res_gmres_raw, Xk_gmres] = KroneckerGMRES(A, B, tol, n^2);
KronekerTime = toc;

% Use the final approximation of the better method (Petrov-Galerkin) as reference
X_ref = Xk_pg{end};
X_ref_norm = norm(X_ref, 'fro');

% Relative Frobenius error for Petrov-Galerkin (dim = 0 for X0 = 0, then dim_pg_cycles)
rel_err_pg = zeros(numel(Xk_pg) + 1, 1);
rel_err_pg(1) = 1; % ||X_ref - 0||_F / ||X_ref||_F = 1
for c = 1:numel(Xk_pg)
    rel_err_pg(c + 1) = norm(X_ref - Xk_pg{c}, 'fro') / X_ref_norm;
end
dim_pg = [0; dim_pg_cycles(:)];

% Relative Frobenius error for Kronecker GMRES (dim = 0, 1, ..., numel(Xk_gmres)-1)
rel_err_gmres = zeros(numel(Xk_gmres), 1);
for k = 1:numel(Xk_gmres)
    rel_err_gmres(k) = norm(X_ref - Xk_gmres{k}, 'fro') / X_ref_norm;
end
dim_gmres = 0:(numel(Xk_gmres) - 1);

% Plot 1: Relative Frobenius error vs. approximation space dimension
rel_err_pg_plot = max(rel_err_pg, eps);

figure('Name', 'Relative Error vs. Approximation Space Dimension', 'Color', 'w');
semilogy(dim_pg, rel_err_pg_plot, '-o', 'LineWidth', 1.6, 'MarkerSize', 6); hold on;
semilogy(dim_gmres, rel_err_gmres, '-', 'LineWidth', 1.6);
grid on;
xlabel('Approximation Space Dimension');
ylabel('Relative Error ||X_{ref} - X_k||_F / ||X_{ref}||_F');
title(sprintf('Relative Frobenius Error vs. Subspace Dimension (n = %d, q = %d)', n, q));
legend(sprintf('Matrix Petrov-Galerkin (max dim = %d)', size(V_pg, 2)), ...
       sprintf('Kronecker GMRES in R^{%d}', n^2), ...
       'Location', 'southwest');

% Plot 2: Residual divided by initial residual vs. approximation space dimension
res0_pg = norm(B * B', 'fro'); % Initial residual norm for X0 = 0
rel_res_pg = [1; res_pg_cycles(:) / res0_pg];
rel_res_pg_plot = max(rel_res_pg, eps);

res0_gmres = res_gmres_raw(1); % Initial residual norm ||rhs||_2 for x0 = 0
rel_res_gmres = res_gmres_raw(:) / res0_gmres;
rel_res_gmres_plot = max(rel_res_gmres, eps);

figure('Name', 'Relative Residual vs. Approximation Space Dimension', 'Color', 'w');
semilogy(dim_pg, rel_res_pg_plot, '-o', 'LineWidth', 1.6, 'MarkerSize', 6); hold on;
semilogy(dim_gmres, rel_res_gmres_plot, '-', 'LineWidth', 1.6);
grid on;
xlabel('Approximation Space Dimension');
ylabel('Relative Residual ||R_k||_F / ||R_0||_F');
title(sprintf('Relative Residual Change vs. Subspace Dimension (n = %d, q = %d)', n, q));
legend(sprintf('Matrix Petrov-Galerkin (max dim = %d)', size(V_pg, 2)), ...
       sprintf('Kronecker GMRES in R^{%d}', n^2), ...
       'Location', 'southwest');

% Plot 3: Minimum and maximum eigenvalues of X_k vs. approximation space dimension
min_eig_pg = zeros(numel(Xk_pg) + 1, 1); % X0 = 0 has min eig 0
max_eig_pg = zeros(numel(Xk_pg) + 1, 1); % X0 = 0 has max eig 0
for c = 1:numel(Xk_pg)
    ev = eig(0.5 * (Xk_pg{c} + Xk_pg{c}'));
    min_eig_pg(c + 1) = min(ev);
    max_eig_pg(c + 1) = max(ev);
end

min_eig_gmres = zeros(numel(Xk_gmres), 1);
max_eig_gmres = zeros(numel(Xk_gmres), 1);
for k = 1:numel(Xk_gmres)
    ev = eig(0.5 * (Xk_gmres{k} + Xk_gmres{k}'));
    min_eig_gmres(k) = min(ev);
    max_eig_gmres(k) = max(ev);
end

figure('Name', 'Extreme Eigenvalues of X_k vs. Approximation Space Dimension', 'Color', 'w');

x_min = min([dim_pg(:); dim_gmres(:)]);
x_max = max([dim_pg(:); dim_gmres(:)]);

% Top panel: Positive eigenvalues on log scale (reveals small positive artifacts)
ax1 = subplot(2, 1, 1);
pos_max_pg = max_eig_pg;
pos_max_pg(pos_max_pg <= 0) = NaN;

pos_max_gmres = max_eig_gmres;
pos_max_gmres(pos_max_gmres <= 0) = NaN;

semilogy(dim_pg, pos_max_pg, '--o', 'LineWidth', 1.6, 'MarkerSize', 6); hold on;
semilogy(dim_gmres, pos_max_gmres, '--', 'LineWidth', 1.6);
xlim([x_min, x_max]);
grid on;
xlabel('Approximation Space Dimension');
ylabel('\lambda_{max}(X_k) > 0');
title(sprintf('Positive Eigenvalue Excursions (Log Scale, n = %d, q = %d)', n, q));
legend('\lambda_{max}(X_k) > 0 - Matrix Petrov-Galerkin', ...
       '\lambda_{max}(X_k) > 0 - Kronecker GMRES', ...
       'Location', 'best');

% Bottom panel: Magnitude of minimum (negative) eigenvalues on log scale
ax2 = subplot(2, 1, 2);
neg_min_pg = -min_eig_pg;
neg_min_pg(neg_min_pg <= 0) = NaN;

neg_min_gmres = -min_eig_gmres;
neg_min_gmres(neg_min_gmres <= 0) = NaN;

semilogy(dim_pg, neg_min_pg, '-o', 'LineWidth', 1.6, 'MarkerSize', 6); hold on;
semilogy(dim_gmres, neg_min_gmres, '-', 'LineWidth', 1.6);
xlim([x_min, x_max]);
grid on;
xlabel('Approximation Space Dimension');
ylabel('-\lambda_{min}(X_k)');
title('Magnitude of Most Negative Eigenvalue (Log Scale)');
legend('-\lambda_{min}(X_k) - Matrix Petrov-Galerkin', ...
       '-\lambda_{min}(X_k) - Kronecker GMRES', ...
       'Location', 'best');

linkaxes([ax1, ax2], 'x');

% Plot 4: Intervals [min_j {lambda_j(Y_k^{uncon}) >= 0}, max_j {lambda_j(Y_k^{uncon}) >= 0}]
num_cycles = numel(Xk_pg);
y_min_pos = nan(num_cycles, 1);
y_max_pos = nan(num_cycles, 1);
n_pos_eigs = zeros(num_cycles, 1);

for c = 1:num_cycles
    k_c = dim_pg_cycles(c);
    Vk = V_pg(:, 1:k_c);
    Yk = Vk' * Xk_pg{c} * Vk;          % Exact k_c x k_c reduced matrix Y_k^{uncon}
    Yk = 0.5 * (Yk + Yk');
    ev_y = real(eig(Yk));
    pos_ev = ev_y(ev_y >= 0);

    n_pos_eigs(c) = numel(pos_ev);
    if ~isempty(pos_ev)
        y_min_pos(c) = min(pos_ev);
        y_max_pos(c) = max(pos_ev);
    end
end

figure('Name', 'Non-negative Eigenvalue Intervals of Y_k^{uncon}', 'Color', 'w');
hold on; box on;
set(gca, 'YScale', 'log');

% Split non-negative eigenvalue counts into three balanced bins (matching Fig. 4 style)
max_pos_count = max(n_pos_eigs);
b1 = max(1, floor(max_pos_count / 3));
b2 = max(b1 + 1, floor(2 * max_pos_count / 3));
b3 = max(b2 + 1, max_pos_count);

idx1 = find(n_pos_eigs >= 0 & n_pos_eigs <= b1 & ~isnan(y_min_pos));
idx2 = find(n_pos_eigs > b1 & n_pos_eigs <= b2 & ~isnan(y_min_pos));
idx3 = find(n_pos_eigs > b2 & ~isnan(y_min_pos));

plotEigenvalueIntervals(dim_pg_cycles(idx1), y_min_pos(idx1), y_max_pos(idx1), [0.85 0.1 0.1], ':');
plotEigenvalueIntervals(dim_pg_cycles(idx2), y_min_pos(idx2), y_max_pos(idx2), [0.1 0.2 0.85], '-');
plotEigenvalueIntervals(dim_pg_cycles(idx3), y_min_pos(idx3), y_max_pos(idx3), [0.45 0.45 0.45], '--');

xlabel('Iterations');
ylabel('Non-negative eigenvalues of Y_k^{uncon}');
title(sprintf('Intervals [min_j \\{\\lambda_j(Y_k^{uncon}) > 0\\}, max_j \\{\\lambda_j(Y_k^{uncon}) > 0\\}] (n = %d)', n));
legend({sprintf('#\\{\\lambda_j > 0\\} \\in [0, %d]', b1), ...
        sprintf('#\\{\\lambda_j > 0\\} \\in [%d, %d]', b1 + 1, b2), ...
        sprintf('#\\{\\lambda_j > 0\\} \\in [%d, %d]', b2 + 1, b3)}, ...
       'Location', 'southwest', 'Interpreter', 'tex');

fprintf('Galerkin time: %.6f seconds\n', GelerkinTime);
fprintf('Kronecker time: %.6f seconds\n', KronekerTime);

function plotEigenvalueIntervals(ks, ymins, ymaxs, col, ls)
    cap_w = 0.35;
    for i = 1:numel(ks)
        x = ks(i);
        lo = ymins(i);
        hi = ymaxs(i);
        if hi > lo && lo > 0
            plot([x, x], [lo, hi], 'Color', col, 'LineStyle', ls, 'LineWidth', 1.1, 'HandleVisibility', 'off');
            plot([x - cap_w, x + cap_w], [hi, hi], 'Color', col, 'LineStyle', '-', 'LineWidth', 1.1, 'HandleVisibility', 'off');
            plot([x - cap_w, x + cap_w], [lo, lo], 'Color', col, 'LineStyle', '-', 'LineWidth', 1.1, 'HandleVisibility', 'off');
        elseif lo > 0
            plot(x, lo, 'Color', col, 'Marker', '_', 'MarkerSize', 6, 'HandleVisibility', 'off');
        end
    end
    plot(nan, nan, 'Color', col, 'LineStyle', ls, 'LineWidth', 1.2);
end