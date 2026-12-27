% Script


load('Example1_sifiss.mat')

[n,p] = size(F);
r = length(A);



S = sparse(n*p,n*p);

for j = 1:r
    S = S + kron(B{j}',A{j}); % Obtain S in its full form, as a sum of kronecker products
end

x = S\F(:); %exact solution

normS = @(x) sqrt(x'*S*x); %energy norm induced by S

% initialization, from 10.1137/15M1032399

L = chol(A{1},'lower'); %same as in the paper above

V = L\F(:,1); % transform the RHS
V = V/norm(V); % normalize

lambda = eig(full(A{2}),full(A{1})); %generalized eigenvalues

alpha = ones(1,r-1); 
alpha(1) = 1-(min(lambda)+max(lambda))/2; % centre them aroun 1, as in eq. 4.3 in the paper

s = [2-alpha(1),1]; % 2 alternating shift parameters

% Rational Galerkin

err = 1; %relative error for X_0=0

for k = 1:50
 
    sk = s(1+mod(k-1,2)); %select the current shift

    for j = 2:r
        M = A{j} + (alpha(j-1)+sk)*A{1}; %construct shifted matrix
        Z(:,j-1) = L'*(M\(L*V(:,k))); %generate new direction, eq. 4.1 in the paper
    end

    Z = Z - V*(V'*Z); %orthogonalize against the existing basis
    Z = Z - V*(V'*Z); %reorthogonalize for numerical stability, comment out for funky results

    V = [V,orth(Z)]; %expand the basis

    Vk = L'\V;%transform the basis back
    d = size(Vk,2);%dimension of the approximate space

    H = speye(d*p); %first term is identity since Vk'*A_1*Vk = I and B_1 = I


    for j = 2:r
        H = H + kron(B{j}',sparse(Vk'*A{j}*Vk)); %construction of the projection system
    end

    C = Vk'*F; %project the right-hand side
    Y = reshape(H\C(:),d,p);  %solve the reduced system

    Xk = Vk*Y; %calculation of approximate solution

    err(k+1) = normS(x-Xk(:))/normS(x); %relative energy norm

    if err(k+1) < 1e-6 %stopping criterion
        break
    end

end

semilogy(err,'-bo')
xlabel('k')
ylabel('Relative energy error')
