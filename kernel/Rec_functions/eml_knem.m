function [z, out, Phi] = eml_knem(yi, ni, G, Gopt, x0, ri, maxit, m, sub_iter, sub_EM, K)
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
        z  = ker_forw(K,x,ktype);
        out.zest(:,it) = z;
        yb = ni.*proj_forw(G, Gopt, z) + ri;
        yy = yi./(yb+yeps);
        yy(yb==0&yi==0) = 1;
        
        zb = proj_back(G, Gopt, ni.*yy);
        xb = ker_back(K,zb,ktype);
        x  = x ./ wx .* xb;
        x(~Gopt.mask) = 0;
    end

    % Initialization model
    if it == 1
        sub_iteration_frame = m;
        %迭代的帧数
        save('trained/sub_iteration_frame.mat','sub_iteration_frame');
        
        sub_iteration = sub_iter;
        % 训练的次数
        save('trained/sub_iteration_frame_number.mat','sub_iteration');
    end


    % save label image and weight image
    temp = x;
    weight_img = wx;
    
    temp = reshape(temp,Gopt.imgsiz(1),Gopt.imgsiz(2));
    weight_img = reshape(weight_img, Gopt.imgsiz(1),Gopt.imgsiz(2));
    
    u_int = temp(Gopt.trunc_range{1}, Gopt.trunc_range{2});
    weight_int = weight_img(Gopt.trunc_range{1}, Gopt.trunc_range{2});
    
    dump(u_int,sprintf('noise_input_2D.img'));
    dump(weight_int,sprintf('weight_img_2D.img'));


    disp('--- I. DIP step ...')


    condaPath = '/home/b110/anaconda3/etc/profile.d/conda.sh';
    condaEnvName = 'ncsnpp';
    pythonScript = 'DIP_OT.py';
    command = sprintf('source %s && conda activate %s && CUDA_VISIBLE_DEVICES=1 python %s', condaPath, condaEnvName, pythonScript);
    
    status = system(command);
    
    if status == 0
        disp('Python script executed successfully.');
    else
        disp('Failed to execute Python script.');
    end
    
    result = touch('DIP_output_2D.img');
    % imgsiz_trunc = 104*104
    result = reshape(result,Gopt.imgsiz_trunc(1), Gopt.imgsiz_trunc(2));
    %imgsiz = 111*111
    DIP_out = zeros(Gopt.imgsiz(1), Gopt.imgsiz(2));
    DIP_out(Gopt.trunc_range{1}, Gopt.trunc_range{2}) = result;
    
    x = DIP_out(:);

    max(x)
    %sub_iteration_frame = sub_iter;
    
   % save('trained/sub_iteration_frame.mat','sub_iteration_frame');
    if it == maxit
       z  = ker_forw(K,x,ktype);
       out.zest(:,it+1) = z(:);
    end
     
end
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
        y = K'*(K*x);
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


    
