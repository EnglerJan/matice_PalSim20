clear; clc; close all;

%% 1. Setup: Lyapunov equation A*X + X*A = b*b^T (Example 2)
n = 1000;          % Size of A; Kronecker system size is n^2 x n^2
tol = 1e-6;        % Target relative error in Frobenius norm
maxit = 100;       % Safety cap on iterations

% Build SPD matrix A = Q * D * Q^T with known eigenvalues between 1 and 100
d = logspace(0, 2, n)';     % n eigenvalues log-spaced from 1 to 100 (kappa = 100)
[Q, ~] = qr(randn(n));      % Random orthogonal matrix Q (Q^T * Q = I)
A = Q*diag(d)*Q';          % Constructing matrix A
A = (A + A') / 2;           % Make sure A is symmetric (rounding errors)

% Build random unit-norm right-hand-side vector b (||b||_2 = 1)
b = randn(n, 1);
b = b / norm(b);

% Compute exact solution X_exact using A = Q * D * Q^T:
% Substituting into A*X + X*A = b*b^T and multiplying by Q^T (left) and Q (right) gives:
%   D * X_tilde + X_tilde * D = bt * bt^T, where X_tilde = Q^T * X * Q and bt = Q^T * b.
% Since D is diagonal, each entry is X_tilde(i,j) = (bt(i)*bt(j)) / (d(i) + d(j)).
bt = Q' * b;
X_exact = Q * ((bt * bt') ./ (d + d')) * Q';
norm_X = norm(X_exact, 'fro'); % Reference norm ||X||_F for relative error

%% 2. CG applied to the Kronecker linear system: (A kron I + I kron A) vec(X) = vec(b*b^T)
% Instead of forming the giant n^2 x n^2 matrix A_cal and n^2 vectors,
% we keep X, R, P in n x n matrix form and use:
%   - Matrix-vector product: A_cal * vec(P) = vec(A*P + P*A)
%   - Dot product of vectors: vec(U)^T * vec(V) = sum(U(:) .* V(:))

X = zeros(n, n);            % Initial guess X_0 = 0
R = b * b';                 % Initial residual R_0 = F - (A*X_0 + X_0*A) = b*b^T
P = R;                      % Initial search direction P_0 = R_0
rho_old = sum(R(:).^2);     % Squared residual norm ||r_0||_2^2 = ||R_0||_F^2

err_cg = zeros(maxit, 1);
for k = 1:maxit
    % Apply Kronecker operator A_cal to search direction P
    Q_mat = A * P + P * A;
    
    % Compute optimal CG step length alpha_k = <R, R> / <P, A_cal(P)>
    alpha = rho_old / sum(P(:) .* Q_mat(:));
    
    % Update approximate solution X_k and residual R_k
    X = X + alpha * P;
    R = R - alpha * Q_mat;
    
    % Evaluate true relative error ||X_exact - X_k||_F / ||X_exact||_F
    err_cg(k) = norm(X_exact - X, 'fro') / norm_X;
    if err_cg(k) <= tol
        err_cg = err_cg(1:k); % Trim unused entries
        break;
    end
    
    % Compute new search direction P_{k+1} = R_{k+1} + beta_k * P_k
    rho_new = sum(R(:).^2);
    P = R + (rho_new / rho_old) * P;
    rho_old = rho_new;
end

%% 3. Galerkin method directly on the matrix equation A*X + X*A = b*b^T 
% Goal: Find X_k = V_k * Y_k * V_k^T where V_k is an orthonormal basis of K_k(A, b),
% satisfying Galerkin orthogonality condition V_k^T * R_k * V_k = 0.

% Arnoldi
V = zeros(n, maxit + 1);   
H = zeros(maxit + 1, maxit);
V(:, 1) = b;                % v_1 = b (already unit norm)

err_G = zeros(maxit, 1);
for k = 1:maxit
    w = A * V(:, k);
    for j = 1:k
        H(j, k) = V(:, j)' * w;
        w = w - H(j, k) * V(:, j);
    end
    h_next = norm(w);
    H(k + 1, k) = h_next;
    V(:, k + 1) = w / h_next;
    
    h_next = norm(w);
    H(k + 1, k) = h_next;
    V(:, k + 1) = w / h_next;
    
    % Impose Galerkin condition V_k^T * (b*b^T - A*X_k - X_k*A) * V_k = 0 ---
    % Substituting X_k = V_k * Y_k * V_k^T and using V_k^T * V_k = I, V_k^T * A * V_k = H_k,
    % and V_k^T * b = e_1 (since v_1 = b and all other v_j are orthogonal to b) yields
    % the small k x k projected Lyapunov equation:
    %   H_k * Y_k + Y_k * H_k = e_1 * e_1^T
    Hk = H(1:k, 1:k);
    [U, Lam] = eig((Hk + Hk') / 2);         % Eigendecomposition H_k = U * Lam * U^T
    lam = diag(Lam);                        % Ritz values (eigenvalues of H_k)
    c = U(1, :)';                           % Projected RHS vector U^T * e_1
    Yk = U * ((c * c') ./ (lam + lam')) * U'; % Exact solution of the projected equation
    
    % Get approximation X_k = V_k * Y_k * V_k^T and error
    Xk = V(:, 1:k) * Yk * V(:, 1:k)';
    err_G(k) = norm(X_exact - Xk, 'fro') / norm_X;
    if err_G(k) <= tol
        err_G = err_G(1:k); % Trim unused entries
        break;
    end
end

%% 4. Plotting


semilogy(1:length(err_cg), err_cg, '-bo'); % CG
hold on;
semilogy(1:length(err_G), err_G, '-rs');   % Galerkin

xlabel('k');
ylabel('Relative Error (F-norm)');
legend({'CG (lin. system)', 'Galerkin (matrix eq.)'});
