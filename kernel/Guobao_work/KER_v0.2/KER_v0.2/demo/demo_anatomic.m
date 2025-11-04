% This is a demo on how to use the kernel method for anatomical-guided
% PET image reconstruction. The PET/MR application of the kernel method is
% described by Will Hutchcroft in 
%
%   W. Hutchcroft, G. Wang, and J. Qi, ?Anatomical-image aided PET 
%   reconstruction by the kernel method,? Journal of Nuclear Medicine, 
%   vol. 55 (suppl. 1), no. Abstract 44, 2014.
%
% The original kernel method is described in the paper
%
%   G. Wang and J. Qi, PET image reconstruction using kernel method, IEEE
%   Transactions on Medical Imaging, 2015, 34(1): 61-71;
%
% G. Wang @ UC Davis, 02/02/2015
%

clear; clc;

% add path
run('D:/matlab/fessler/irt/setup');  
run('../KER_v0.2/setup');  

% image size
imgsiz = [256 256]; 

%% system matrix
sysflag = 1;  % 1: using Fessler's IRT; 
              % 0: using your own system matrix G 
disp(':: 1. Generating system matrix G ...')
if sysflag
    % require Fessler's IRT matlab toolbox to generate a system matrix
    ig = image_geom('nx', imgsiz(1), 'ny', imgsiz(2), 'fov', 32);

    % field of view
    ig.mask = ig.circ(10, 10) > 0;

    % system matrix G
    prjsiz = [256 192];
    sg = sino_geom('par', 'nb', 256, 'na', 192, 'dr', 32 / 256, 'strip_width', 'dr');
    G  = Gtomo2_strip(sg, ig, 'single', 1);
    Gopt.mtype  = 'fessler';
    Gopt.ig     = ig;
    Gopt.imgsiz = imgsiz;
else
    Gfold = ''; % where you store your system matrix G;
    load([Gfold, 'G']);	% load matrix G
    Gopt.mtype  = 'matlab';
    Gopt.imgsiz = imgsiz;
end

%% simulate PET data
disp(':: 2. Simulating PET data ...')

% load the original image
load('brain_data');

% noisy measurements
count = 2e5; % a total of 200k events
proj  = proj_forw(G, Gopt, x0); 
ai = exp(- proj_forw(G, Gopt, ct) );  % attenuation factor
ri = mean(ai(:).*proj(:)) * 0.2 * ones(size(proj));  % 20% uniform background
y0 = ai.*proj + ri; % noiseless projection
cs = count / sum(y0(:));
y0 = cs * y0;
ri = cs * ri;
yi = poissrnd(y0); % noisy projection
ni = ai*cs; % normalization factor

%% MLEM reconstruction

xinit = [];
maxit = 60;
tic;
x = eml_kem(yi, ni, G, Gopt, xinit, ri, maxit); 
x = gaussfilt(x,imgsiz,7);
toc;
X{1} = x(:); 


%% Kernelized EM 
% build a kernel matrix from anatomical image (MRI)

% Extract features using a 3x3 patch 
R = buildNbhd(imgsiz, 'cube', 3);
P = [[1:prod(imgsiz)]' R.N]; 
U = mr(P);  % feature vectors
U = U * diag(1./std(U,1)); % normalization
            
% building kernel matrix K using a local window k x k
k     = 7;
sigma = 1;
tic;
[N, W] = buildKernel(imgsiz, 'cube', k, U, 'radial', sigma, 1);
K = buildSparseK(N, W);
toc;

% kernel-based reconstruction
tic;
[a, out{2}] = eml_kem(yi, ni, G, Gopt, xinit, ri, maxit, K); 
x = K*a; % NOTE: output of eml_kem.m is the kernel coefficient a
toc;
X{2} = x(:);

%% display
ftitle = {'EM + PostSmooth','KEM'};
for i = 1:length(X)
    x = X{i};
    figure,imagesc(reshape(x,imgsiz),[0 120]); axis image;
    set(gca,'FontSize',16); axis off; colormap(jet);
    title(sprintf('%s',ftitle{i}))  
end


