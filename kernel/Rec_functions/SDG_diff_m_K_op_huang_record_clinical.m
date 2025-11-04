function [z_nomal, z_k_out, out, Phi] = eml_Kdiff(yi, ni, ai, G, Gopt, x0, ri, maxit, m, sub_EM, K, W, N, X0)
%--------------------------------------------------------------------------
% Neural KEM main function for PET image reconstruction. 
%
%
%--------------------------------------------------------------------------
% INPUT:
%   yi          sinogram in vector
%   ni          multiplicative factor (normalization, attenuation), can be empty
%   G           system matrix
%   Gopt        option set for G, can be empty if G is a matlab sparse matrix
%   ri          添加因子（随机和散射），可空
%   x0          初始图像估计值，可以为空
%   maxit       最大迭代次数
%   m           Reconstructed frame
%   sub_iter    神经网络学习的子迭代次数
%   sub_EM      EM 更新的子迭代次数
%   K           kernel matrix accounting for image piror

%
% OUTPUT
%   z       image estimate in vector
%   out     output
%   Phi     objective function value
%
%--------------------------------------------------------------------------
% Programmer: Siqi Li @ UC Davis, Wang Lab, 12/29/2021
% 
%--------------------------------------------------------------------------
%% check inputs
imgsiz = Gopt.imgsiz;
numpix = prod(imgsiz);
if isempty(x0)
    x0 = ones(numpix,1);
end
[yi, ri, ni] = sino_preprocess(yi, ri, ni);
G_matrix = G.arg.matrix;
ig_mask = Gopt.ig.mask;  ig_mask = ig_mask(:);
save('/home/lqg/Desktop/ncsnpp/score_sde_pytorch-main/exported_data/sin.mat', 'G', 'yi', 'ni', 'ri', 'ai', 'ig_mask', 'G_matrix');


if isempty(sub_iter)
    sub_iter = 150;
end

if isempty(sub_EM)
    sub_EM = 1;
end

if nargin<11
    K = speye(numpix);
end
ktype = 'org';

% set Gopt
Gopt = setGopt(ni, G, Gopt);
Gopt.sens = ker_back(K,Gopt.sens,ktype); % MUST
if isempty(maxit)
    maxit = 10;
end

% initialization
x    = max(mean(x0(:))*1e-9,x0(:)); 
z(~Gopt.mask) = 0;
z    = K * x;
yeps = mean(yi(:))*1e-9;
wx   = Gopt.sens;

% output
if nargin>1
    out = []; Phi = [];
end
out.xest = zeros(length(x(:)), min(maxit,ceil(maxit/Gopt.savestep)+1));
t1 = cputime;

Gopt.savestep = 1;

best_MSE = Inf;
best_frame_dir = '';

initial_K = K;



%% iterative loop
for it = 1:maxit     
    
    fprintf('frame %d Iteration %d\n', m, it);
    % save data
    if Gopt.disp
        fprintf('iteration %d\n',it);
    end
    if nargout>1 && ( it==1 || rem(it,Gopt.savestep)==0 )
        itt = min(it, floor(it/Gopt.savestep) + 1);
        out.step(itt)   = it;
        out.time(:,itt) = cputime - t1;        
        out.xest(:,itt) = x;
        
    end
    % EM update
    for ii = 1:sub_EM
        z = ker_forw(K,x,ktype);
        out.zest(:,it) = z;
        yb = ni.*proj_forw(G, Gopt, z) + ri;
        yy = yi./(yb+yeps);
        yy(yb==0&yi==0) = 1;
        
        zb = proj_back(G, Gopt, ni.*yy);
        xb = ker_back(K,zb,ktype);
        x  = x ./ wx .* xb;
        x(~Gopt.mask) = 0;
    end


    real_x = X0(:, m);
    % imwrite(reshape(mat2gray(real_x),111,111), './result/x_real.png');
    frame_dir = sprintf('./result/frame_%d/', m);
    if ~exist(frame_dir, 'dir')
        mkdir(frame_dir);
    end

     
     condaPath = '/home/lqg/anaconda3/etc/profile.d/conda.sh';
     condaEnvName = 'GMX';


    disp('--- I. Diffusion step ---')
    xx = ker_forw(K, x, ktype);
    diffusion_input = reshape(xx, Gopt.imgsiz(1), Gopt.imgsiz(2));

    % stack input to 3 ch  (111, 111) -> (3, 128, 128)
    data1 = reshape_img1(diffusion_input, 1);
    alpha = reshape(x, Gopt.imgsiz(1), Gopt.imgsiz(2));
    data2 = reshape_img1(alpha, 1);


    save('/home/lqg/Desktop/ncsnpp/score_sde_pytorch-main/dataset/Kem_test_time/prior.mat', 'data1');
    save('/home/lqg/Desktop/ncsnpp/score_sde_pytorch-main/dataset/Kem_test_time/prior2.mat', 'data2');

    save('/home/lqg/Desktop/ncsnpp/score_sde_pytorch-main/temp/it.mat', 'it'); 
    save('/home/lqg/Desktop/ncsnpp/score_sde_pytorch-main/temp/frame.mat', 'm'); 
    condaEnvName = 'GMX';
    pythonScript_K = '/home/lqg/Desktop/ncsnpp/score_sde_pytorch-main/Kem_out_time_sq_PWLS.py';
    command_K = sprintf('source %s && conda activate %s && CUDA_VISIBLE_DEVICES=0 python %s', condaPath, condaEnvName, pythonScript_K);
    status = system(command_K);
    if status == 0
        disp('diffusion step executed successfully.');
    else
        disp('Failed to execute diffusion step.');
    end

    
    load('/home/lqg/Desktop/ncsnpp/score_sde_pytorch-main/result/mat_gt/diffusion_out.mat');
    load('/home/lqg/Desktop/ncsnpp/score_sde_pytorch-main/result/mat_gt/diffusion_out2.mat');

    diffusion_out = double(diffusion_out);
    diffusion_out2 = double(diffusion_out2);

    

    

    % xx = reshape_img(diffusion_out, 0);
    % xx2 = reshape_img(diffusion_out2, 0);

    xx = reshape_img1(diffusion_out, 0);
    xx2 = reshape_img1(diffusion_out2, 0);


    xx = reshape(xx, Gopt.imgsiz(1) * Gopt.imgsiz(2), 1);
    xx2 = reshape(xx2, Gopt.imgsiz(1) * Gopt.imgsiz(2), 1);

    
    logFileName = fullfile(frame_dir, 'iteration_log.txt');
    logFile = fopen(logFileName, 'a');  % 'a' appends to the file

    fprintf(logFile, 'FRAME %d Iteration %d\n', m, it);


    disp('--- III. SGD step ---')
    % a
    % alpha = xx2;
    alpha = xx2;
    save('/home/lqg/Desktop/kernel/A_table/alpha.mat', 'alpha');

    % x_gt / diffusion_out
    
    
    x_gt = xx;
    save('/home/lqg/Desktop/kernel/A_table/x_gt.mat', 'x_gt');
    load('kernelData.mat'); 

    % 'kernelData.mat' : 'K' 'k_radial' 'k_poly' 'sigma' 'weights' 'U'
    % 在这里试梯度下降法，具体目标函数为||x_gt - K @ alpha||^2 , 其中x_gt, alpha 为(12321, 1) 核矩阵K 构造方式为 buildKernel 函数和 buildSparseK
    % 优化参数为sigma, weights

    learning_rate1 = 0.001;
    learning_rate2 = 0.001;

    max_iters = 30;
    if m < 10
        max_iters = 20;
    else 
        max_iters = 10;
    end

    tolerance = 1e-5;

    current_sigma = sigmas;
    current_weights = weights;

    for its = 1 : max_iters

        % update kernel matrix
        K = 1;
        K_U = sparse(size(k_radial));
        for i = 1:length(current_sigma)
            [N, W] = buildKernel(imgsiz, 'knn', 48, U, 'radial', current_sigma(i));
            k_radial{i} = buildSparseK(N, W);
            K = K .* k_radial{i};
        end
        K_U = K;
        for i = 1:length(current_weights)
            % [N, W] = buildKernel(imgsiz, 'knn', 48, U, 'poly', current_weights(i));
            % k_poly{i} = buildSparseK(N, W);
            K = K + current_weights(i) * k_poly{i};
        end

        % loss
        zz = ker_forw(K, x, ktype);
        % x_gt = X0(:, m);
        e = x_gt - zz; 
        current_MSE = 10 * log10( sum(e.^2) / sum(x_gt.^2) );
        fprintf('--- For loop Iteration %d: Current MSE: %f\n', its, current_MSE);

        % grdient caculate
        grad_sigma = zeros(size(current_sigma)); 
        grad_weights = zeros(size(current_weights)); 

        for u = 1 : length(current_sigma)
            k_radial_u = k_radial{u};        % sparse N×N
            sigma_u = current_sigma(u);

            L = spfun(@log, k_radial_u);     
            d_k_radial = (-2 / sigma_u) * (k_radial_u .* L);  

            % prod_except = spfun(@(x) x, K_U);
            mask = k_radial_u ~= 0;                 
            prod_except = (K_U ./ (k_radial_u + ~mask));  
            prod_except(~mask) = 0;                 

            grad_sigma_matrix = prod_except .* d_k_radial;  

            temp_vec = grad_sigma_matrix * alpha;       % (N×1)
            grad_sigma(u) = -2 * (e' * temp_vec);
        end
          
        for g = 1:length(current_weights)
            partial_K_weight = k_poly{g};
            grad_weights(g) = -2 * (e' * partial_K_weight * alpha);       %'
        end

        norm_grad_sigma = norm(grad_sigma, 2);
        norm_grad_weights = norm(grad_weights, 2);

        if norm_grad_sigma > 0
            grad_sigma_normalized = grad_sigma / norm_grad_sigma;
        else
            grad_sigma_normalized = grad_sigma;  % 如果梯度为零，则不更新
        end

        if norm_grad_weights > 0
            grad_weights_normalized = grad_weights / norm_grad_weights;
        else
            grad_weights_normalized = grad_weights;  % 如果梯度为零，则不更新
        end

        % disp('--- Updating Parameters ---');
        current_sigma = current_sigma - learning_rate1 * grad_sigma_normalized;
        current_weights = current_weights - learning_rate2 * grad_weights_normalized;
        current_sigma;
        current_weights;
        if its % 10 == 0
            % no thing
        end

        if norm([grad_sigma_normalized, grad_weights_normalized], 2) < tolerance || it == max_iters
            fprintf('--- Converged after %d iterations.\n', it);
            break;
        end
    end


    sigmas = current_sigma;  weights = current_weights;


    zz = ker_forw(K, alpha, ktype);
    originl_zz = ker_forw(originl_K, x, ktype);
    % current_MSE = 10 * log10(sum((zz - X0(:, m)).^2) / sum(X0(:, m).^2));
    current_MSE = 10 * log10(sum((x_gt - X0(:, m)).^2) / sum(X0(:, m).^2));
    originl_MSE = 10 * log10(sum((originl_zz - X0(:, m)).^2) / sum(X0(:, m).^2));
    current_diff_MSE = current_MSE;
    
    fprintf('--- Iteration %d: Current MSE: %f\n', it, current_MSE);    
    fprintf(logFile, 'II. KERNEL REGULARIZED : Iteration %d: Current MSE: %f\n', it, current_MSE);

    save('kernelData.mat', 'K', 'k_radial', 'k_poly', 'sigmas', 'weights', 'U');
    
    % Check and update best result
    if current_diff_MSE < best_MSE
        best_MSE = current_diff_MSE;
        best_frame_dir = sprintf('result/frame_%d/', m);
        if ~exist(best_frame_dir, 'dir')
            mkdir(best_frame_dir);
        end
        
        % Save the current best reconstructed image
        best_img_mat = reshape(xx, Gopt.imgsiz(1), Gopt.imgsiz(2));
        save(fullfile(best_frame_dir, 'best_result.mat'), 'best_img_mat');
        imwrite(mat2gray(best_img_mat), fullfile(best_frame_dir, 'best_result.png'));
        
        % Save the corresponding ground truth
        label_img_mat = reshape(X0(:, m), Gopt.imgsiz(1), Gopt.imgsiz(2));
        save(fullfile(best_frame_dir, 'label.mat'), 'label_img_mat');
        imwrite(mat2gray(label_img_mat), fullfile(best_frame_dir, 'label.png'));

        % Save the best MSE value in a txt file
        mse_file = fullfile(best_frame_dir, 'best_MSE.txt');
        fileID = fopen(mse_file, 'w');
        fprintf(fileID, 'Best MSE: %f\n', best_MSE);
        fclose(fileID);

        % Record the best MSE value
        fprintf('--- Updated Best MSE for Frame %d: %f\n', m, best_MSE);
    end

    % x = alpha;
    x = xx;

    
    if it == maxit

        z_nomal  = ker_forw(K, alpha, ktype);
        % z_k_out = zz;
        z_k_out = alpha;

        out.zest(:,it+1) = z_k_out;   
        out.xest(:,it+1) = z_nomal;
        
    end
    

end
fclose(logFile);
% last update
%%%%%%%%%%%%%%%%z  = ker_forw(K,x,ktype);
proj_clear(Gopt);

% ------------------------------------------------------------------------
% kernel forward projection
% ------------------------------------------------------------------------
function y = ker_forw(K, x, type)
    switch type
        case 'org'
            y = K * x;
        case 'psd'
            y = K'*(K*x);  %'
    end

% ------------------------------------------------------------------------
% kernel back projection
% ------------------------------------------------------------------------
function x = ker_back(K, y, type)
    switch type
        case 'org'
            x = K' * y;
        case 'psd'
            x = K'*(K*y);
    end

function x = reshape_img(img, flag)
    if flag == 1
        % Case 1: 堆叠和插值操作 (111, 111) -> (3, 128, 128)
        if size(img, 1) == 111 && size(img, 2) == 111
            % Step 1: 堆叠为 (111, 111, 3)
            B = repmat(img, [1, 1, 3]);
            
            % Step 2: 插值到 (128, 128) for each channel
            C = zeros(128, 128, 3);  % Pre-allocate memory
            for i = 1:3
                C(:,:,i) = imresize(B(:,:,i), [128, 128]);
            end
            
            % Step 3: 重新排列维度为 (3, 128, 128)
            x = permute(C, [3, 1, 2]);
        else
            error('Input image must be of size (111, 111) for flag = 1.');
        end
    else
        % Case 2: 逆向操作 (3, 128, 128) -> (111, 111)
        if size(img, 1) == 3 && size(img, 2) == 128 && size(img, 3) == 128
            % Step 1: 重新排列维度为 (128, 128, 3)
            C = permute(img, [2, 3, 1]);
            
            % Step 2: 插值回 (111, 111) for each channel
            B = zeros(111, 111, 3);
            for i = 1:3
                B(:,:,i) = imresize(C(:,:,i), [111, 111]);
            end
            
            % Step 3: 取平均值 (111, 111)
            x = mean(B, 3);
        else
            size(img)
            error('Input image must be of size (3, 128, 128) for flag ~= 1.');
        end
    end


function x = reshape_img1(img, flag)
    if flag == 1
        % Case 1: Stack and pad (111, 111) -> (3, 128, 128) using zero-padding.
        if size(img, 1) == 111 && size(img, 2) == 111
            new_size = 128;
            pad_total = new_size - 111;
            pad_pre = floor(pad_total/2);   
            pad_post = pad_total - pad_pre;   
            padded = padarray(img, [pad_pre, pad_pre], 0, 'pre');
            padded = padarray(padded, [pad_post, pad_post], 0, 'post');
            

            rep = repmat(padded, [1, 1, 3]);  
            
            x = permute(rep, [3, 1, 2]);
        else
            error('Input image must be of size (111, 111) for flag = 1.');
        end
    else
        % Case 2: Center-crop (3, 128, 128) -> (111, 111)
        if size(img, 1) == 3 && size(img, 2) == 128 && size(img, 3) == 128

            img_perm = permute(img, [2, 3, 1]);
            
            crop_total = 128 - 111; 
            start_idx = floor(crop_total/2) + 1; 
            end_idx = start_idx + 111 - 1;         
            
            cropped = img_perm(start_idx:end_idx, start_idx:end_idx, :);  % 111 x 111 x 3
            
            x = mean(cropped, 3);  % Resulting in a 111 x 111 image.
        else
            error('Input image must be of size (3, 128, 128) for flag ~= 1.');
        end
    end
