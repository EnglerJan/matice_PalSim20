%discretization

t = linspace(-1,1,17);
[x,y] = ndgrid(t,t);

xy = [x(:),y(:)];
bound = find(abs(x(:)) == 1 | abs(y(:)) == 1);

nodes = reshape(1:289,17,17);
v = nodes(1:16,1:16);
ev = v(:) + [0 1 18 17];


%stochastic discretization
m = 5;
degree = 3;

[~,nu] = stoch_indset(degree,m);
nu = sortrows(nu);
P = size(nu,1);

KL = stoch_kl_eigens(1,1,0.3,2,2,m);

%matrices generation

[K0,f0] = stoch_femq1_setup(xy,ev,nu,P,m,m,KL);

[A,f] = stoch_imposebc(K0,f0,xy,bound,nu,P,m,m);

B = stoch_gmatrices(nu,P,m);

F = reshape(f,[],P);



save('Example1_sifiss.mat','A','B','F')