function K = buildSparseK(N, W, J, numvox)
%--------------------------------------------------------------------------
% generate a sparse kernel matrix K
%
% gbwang@ucdavis.edu (05-20-2013)
%

% check input variables
if nargin<3 | isempty(J)
    J = [1:size(N,1)]';         %'
end
if nargin<4 | isempty(numvox)
    numvox = size(N,1);
end

% create K
K = sparse(J, J(N(:,1)), W(:,1), numvox, numvox);
for n = 2:size(N,2)
    Kn = sparse(J, J(N(:,n)), W(:,n), numvox, numvox);
    K  = K + Kn;
end

% prevent any all-zeros rows
sumK = full(sum(K,2));
idx = sumK==0;
K(idx,idx) = 1;

% make symmetric
K = ( K' + K )/2;           %'
K = make_sym(K);            