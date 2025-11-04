function [proj, G, Gopt] = image_to_projection(img, sysflag, imgsiz, prjsiz)
% IMAGE_TO_PROJECTION 将3D图像转为投影数据 (sinogram)
% 输入:
%   img      - 输入3D图像 [rows, cols, depths]
%   sysflag  - 系统矩阵标志 (1:使用Fessler IRT, 0:使用自定义系统矩阵)
%   imgsiz   - 图像尺寸 [height, width]
%   prjsiz   - 投影尺寸 [nb, na] (nb:投影线数量, na:角度数量)
% 输出:
%   proj     - 投影数据 [投影线数量×角度数量×帧数]
%   G        - 系统矩阵
%   Gopt     - 系统矩阵选项结构体

%% ===== 1. 生成系统矩阵 =====
disp('--- Generating system matrix G ...');
ig = image_geom('nx', imgsiz(1), 'ny', imgsiz(2), 'fov', 33.3);
ig.mask = ig.circ(16, 16) > 0;  % 创建圆形ROI掩码

if sysflag == 1
    % 使用Fessler IRT生成系统矩阵
    sg = sino_geom('par', 'nb', prjsiz(1), 'na', prjsiz(2), ...
                   'dr', 70/prjsiz(1), 'strip_width', 'dr');
    G = Gtomo2_strip(sg, ig, 'single', 1);
    Gopt.mtype = 'fessler';
else
    % 使用自定义系统矩阵 (此处需要用户自定义加载逻辑)
    error('Custom system matrix loading not implemented in this example');
end

Gopt.ig = ig;
Gopt.imgsiz = imgsiz;
Gopt.disp = 0;
Gopt.imgsiz_trunc = [104, 104]; 
Gopt.trunc_range = {4:107, 4:107};  % 图像截断范围

%% ===== 2. 图像预处理 =====
disp('--- Processing input image ...');
target_size = [111, 111, 6];  % 目标图像尺寸 [height, width, depth]

% 计算裁剪范围
start_row = floor((size(img, 1) - target_size(1)) / 2) + 1;
end_row = start_row + target_size(1) - 1;
start_col = floor((size(img, 2) - target_size(2)) / 2) + 1;
end_col = start_col + target_size(2) - 1;
start_depth = floor((size(img, 3) - target_size(3)) / 2) + 1;
end_depth = start_depth + target_size(3) - 1;

% 执行中心裁剪
X0 = img(start_row:end_row, start_col:end_col, start_depth:end_depth);
X0 = reshape(X0, [], size(X0, 3));  % 重塑为 [像素数×帧数] 矩阵

%% ===== 3. 执行前向投影 =====
disp('--- Performing forward projection ...');
num_frames = size(X0, 2);
proj = zeros(prjsiz(1)*prjsiz(2), num_frames);  % 预分配投影数据矩阵

for m = 1:num_frames
    % 提取单帧图像
    frame_img = reshape(X0(:, m), imgsiz(1), imgsiz(2));
    
    % 执行图像截断 (基于Gopt.trunc_range)
    truncated_img = frame_img(Gopt.trunc_range{1}, Gopt.trunc_range{2});
    
    % 系统矩阵乘法 (前向投影)
    proj(:, m) = G * truncated_img(:);
end

%% ===== 4. 添加噪声和背景 (可选) =====
% 注释: 以下代码模拟PET成像中的物理效应，可根据需要启用
%{
% 计算衰减因子function [proj, G, Gopt] = image_to_projection(img, sysflag, imgsiz, prjsiz)
% IMAGE_TO_PROJECTION 将3D图像转为投影数据 (sinogram)
% 输入:
%   img      - 输入3D图像 [rows, cols, depths]
%   sysflag  - 系统矩阵标志 (1:使用Fessler IRT, 0:使用自定义系统矩阵)
%   imgsiz   - 图像尺寸 [height, width]
%   prjsiz   - 投影尺寸 [nb, na] (nb:投影线数量, na:角度数量)
% 输出:
%   proj     - 投影数据 [投影线数量×角度数量×帧数]
%   G        - 系统矩阵
%   Gopt     - 系统矩阵选项结构体

%% ===== 1. 生成系统矩阵 =====
disp('--- Generating system matrix G ...');
ig = image_geom('nx', imgsiz(1), 'ny', imgsiz(2), 'fov', 33.3);
ig.mask = ig.circ(16, 16) > 0;  % 创建圆形ROI掩码

if sysflag == 1
    % 使用Fessler IRT生成系统矩阵
    sg = sino_geom('par', 'nb', prjsiz(1), 'na', prjsiz(2), ...
                   'dr', 70/prjsiz(1), 'strip_width', 'dr');
    G = Gtomo2_strip(sg, ig, 'single', 1);
    Gopt.mtype = 'fessler';
else
    % 使用自定义系统矩阵 (此处需要用户自定义加载逻辑)
    error('Custom system matrix loading not implemented in this example');
end

Gopt.ig = ig;
Gopt.imgsiz = imgsiz;
Gopt.disp = 0;
Gopt.imgsiz_trunc = [104, 104]; 
Gopt.trunc_range = {4:107, 4:107};  % 图像截断范围

%% ===== 2. 图像预处理 =====
disp('--- Processing input image ...');
target_size = [111, 111, 18];  % 目标图像尺寸 [height, width, depth]

% 计算裁剪范围
start_row = floor((size(img, 1) - target_size(1)) / 2) + 1;
end_row = start_row + target_size(1) - 1;
start_col = floor((size(img, 2) - target_size(2)) / 2) + 1;
end_col = start_col + target_size(2) - 1;
start_depth = floor((size(img, 3) - target_size(3)) / 2) + 1;
end_depth = start_depth + target_size(3) - 1;

% 执行中心裁剪
X0 = img(start_row:end_row, start_col:end_col, start_depth:end_depth);
X0 = reshape(X0, [], size(X0, 3));  % 重塑为 [像素数×帧数] 矩阵

%% ===== 3. 执行前向投影 =====
disp('--- Performing forward projection ...');
num_frames = size(X0, 2);
proj = zeros(prjsiz(1)*prjsiz(2), num_frames);  % 预分配投影数据矩阵

for m = 1:num_frames
    % 提取单帧图像
    frame_img = reshape(X0(:, m), imgsiz(1), imgsiz(2));
    
    % 执行图像截断 (基于Gopt.trunc_range)
    truncated_img = frame_img(Gopt.trunc_range{1}, Gopt.trunc_range{2});
    
    % 系统矩阵乘法 (前向投影)
    proj(:, m) = G * truncated_img(:);
end

%% ===== 4. 添加噪声和背景 (可选) =====
% 注释: 以下代码模拟PET成像中的物理效应，可根据需要启用
%{
% 计算衰减因子
u = zeros(imgsiz);  % 衰减图 (此处为零表示无衰减)
ai = exp(-repmat(G * u(:), [1 num_frames]));  

% 添加20%均匀背景
ri = repmat(mean(ai.*proj, 1) * 0.2, [size(proj,1) 1]);  
y0 = ai.*proj + ri; 

% 调整计数水平 (800万事件)
count = 8e6; 
cs = count / sum(y0(:));
y0 = cs * y0;

% 添加泊松噪声
proj = poissrnd(y0); 
%}

disp('--- Forward projection completed ---');
end
u = zeros(imgsiz);  % 衰减图 (此处为零表示无衰减)
ai = exp(-repmat(G * u(:), [1 num_frames]));  

% 添加20%均匀背景
ri = repmat(mean(ai.*proj, 1) * 0.2, [size(proj,1) 1]);  
y0 = ai.*proj + ri; 

% 调整计数水平 (800万事件)
count = 8e6; 
cs = count / sum(y0(:));
y0 = cs * y0;

% 添加泊松噪声
proj = poissrnd(y0); 
%}

end