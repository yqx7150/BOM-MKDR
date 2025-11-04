clear; clc;

run('Guobao_work/KER_v0.2/KER_v0.2/setup.m');
run('Guobao_work/fessler/irt/setup.m');
addpath('Rec_functions');
addpath('functions');

% image size
imgsiz = [111 111]; 

% load('/home/lqg/Desktop/kernel/A_table/ZHOU_KAI_XUE_Z-985.mat');
% load('/home/lqg/Desktop/kernel/A_table/WANG_JIN_YING_Z-1005.mat');
% load('/home/lqg/Desktop/kernel/A_table/LU_YAN_Z-1007.mat');
 load('./A_table/WANG_JIN_YING_Z-1119.mat');
% load('/home/lqg/Desktop/kernel/A_table/SHI_DENG_JU_Z-809.mat');

% initial estimate
xinit = [];
load ('./A_table/project_WANG_1119.mat'); 
numfrm = length(dt);
%% Build image prior for kernel matrix and neural network input
disp('---Building kernel matrix---')
M = {[1:2],[3:4], [4:6]};
for i = 1:length(M)
        y_i = sum(yi(:,M{i}),2);
        n_i = sum(ni(:,M{i}),2);
        r_i = sum(ri(:,M{i}),2);
        [x, out] = eml_kem(y_i, n_i, G, Gopt, xinit, r_i, 100); 
        x = gaussfilt(x,imgsiz,3);
        U(:,i) = x(:) / sum(dt(M{i}));
end
U = U * diag(1./std(U,1)); % normalization
K_input_data = zeros(111,111,numfrm);
for i = 1:numfrm
        [x, out] = eml_kem(yi(:,i), ni(:,i), G, Gopt, xinit, ri(:,i), 100); 
        
        x = gaussfilt(x,imgsiz,3);
        K_input_data(:,:, i) = x;
end



%% build the kernel matrix K using k nearest neighbors

disp('---Building Multiply Kernel---')
sigmas = rand(1, 3);   % 生成 1x3 的随机数组，范围在 [0, 1]
weights = rand(1, 3);  % 同样生成 1x3 的随机数组，范围在 [0, 1]
% sigmas = [0.25,0.3,0.4]
% weights = [0.33,0.33,0.33]
kernel_nbrtyp = 'knn';
kernels = {'radial', 'poly'};

%--------------------------------------------------------% radial
k_radial = {};

for i = 1:length(sigmas)
    [N, W] = buildKernel(imgsiz, kernel_nbrtyp, 48, U, kernels{1}, sigmas(i));
    k_radial{i} = buildSparseK(N, W);
end

%--------------------------------------------------------% poly
k_poly = {};
for i = 1:length(weights)
    [N, W] = buildKernel(imgsiz, kernel_nbrtyp, 48, U, kernels{2}, weights(i));
    k_poly{i} = buildSparseK(N, W);
end

K = 1;
for i = 1: length(sigmas)
    K = K .* k_radial{i};
end
for i = 1: length(weights)
    K = K + weights(i) * k_poly{i};
end

save('kernelData.mat', 'K', 'k_radial', 'k_poly', 'sigmas', 'weights', 'U');


%% Setting
mm = 10; 
maxit = 1; 
sub_EM = 15; 

tic;
num_iterations = numfrm;
MSE_total = zeros(numfrm);

test_frame = [1:6];
z = zeros(12321, num_iterations); 
initial_K = K;
out_it = zeros(12321, maxit + 1, length(test_frame));
for i = 1:length(test_frame)
    j = test_frame(i);
    % j = i;
    
    disp('---REC Frame---')
    K = initial_K;
    [z_nomal,z_k_out, out, Phi] = SDG_diff_m_K_op_huang_record_clinical(yi(:,j), ni(:,j), ai(:,j),G, Gopt, xinit, ri(:,j), maxit, j, sub_EM, K, W, N, X0); 

    out_it(:,:,i) = out.zest;
    
    MSE_K = 10*log10(sum((z_k_out-X0(:,j)).^2)/sum(X0(:,j).^2));
    MSE_total(j) = MSE_K;
    fprintf('----------SDG_diff, The MSE of %d frame is %f : %f\n----------', j, MSE_K);   
end
save("BOM_MKDG_rs_clinical_WANG_JIN_YING_Z-1119_show.mat", "out_it");

toc;




