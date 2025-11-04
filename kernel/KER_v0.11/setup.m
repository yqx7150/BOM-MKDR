% set up matlab path for APPLE

% look for directory where this file setup.m is installed
if ~exist('APPLEdir', 'var')
	APPLEdir = which('setup');
	APPLEdir = fileparts(APPLEdir);
end

if APPLEdir(end) ~= filesep % make sure there is a '/' at end of directory
	APPLEdir = [APPLEdir filesep];
end

path([APPLEdir 'demo'], path);       % demo
path([APPLEdir 'eml'], path);        % emission image reconstruction
path([APPLEdir 'utils'], path);      % utils
path([APPLEdir 'work'], path);       % work: my own work folder
