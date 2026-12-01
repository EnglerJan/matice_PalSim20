function [X,V] = galerkin_one_side(F,A,G,max_iter,s)
%https://doi.org/10.1137/15M1032399   <-vysvetlenie postupu....



[U,S,Z] = svd(full(F),'econ');
f0 = U(:,1)*S(1,1);       
g0 = Z(:,1);

v = f0/norm(f0);
V = v;
n = size(F,1);
p = size(F,2);


if nargin < 5
    s = [];
end

for j = 1:max_iter

    W = [];
    for r = 2:numel(A)
        if isempty(s)
            z = A{r} * v;                 
        else
            sj = s(1 + mod(j-1,numel(s)));
            z = (A{r} + sj*eye(n)) \ v;    
        end

        W = [W,z];
    end


    W = W - V*(V'*W);
    W = W - V*(V'*W);

    [U,S,~] = svd(W,'econ');
    sigma = diag(S);

    if ~isempty(sigma) && sigma(1) > 1e-12
        q = find(cumsum(sigma) >= 0.99*sum(sigma),1);
        q = min([q, sum(sigma > 1e-12), n-size(V,2)]);
        V = [V, U(:,1:q)];
    end

    % Solve the projected equation
    d = size(V,2);
    H = sparse(d*p,d*p);

    for r = 1:numel(A)
        H = H + kron(sparse(G{r}.'), sparse(V'*A{r}*V));
    end

    C = (V'*f0)*g0';
    Y = reshape(H \ C(:),d,p);
    X = V*Y;

    R = F;
    for r = 1:numel(A)
        R = R - A{r}*X*G{r};
    end

    if norm(R,'fro')/norm(F,'fro') < 1e-6
        break
    end

    if j+1 > size(V,2)
        break
    end

    v = V(:,j+1);
end
end

    
        