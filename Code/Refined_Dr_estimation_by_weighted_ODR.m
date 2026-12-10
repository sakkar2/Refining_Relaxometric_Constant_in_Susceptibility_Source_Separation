%% Refined Dr estimation by weighted orthogonal distance regression (ODR) - v3
%
% Dr,para is estimated from subject-wise ROI mean values using a weighted
% ODR (errors-in-variables) fit with two models:
%
%   2D model (linear) : R2' = a*QSM + c          (deep gray matter ROIs)
%   3D model (planar) : R2' = a*QSM + b*MT + c   (deep gray + white matter ROIs)
%
% where the slope "a" corresponds to Dr,para (Hz/ppm) and MT is an MT-related map (MTsat, or F for the CSU dataset).
%
% Weighted ODRr
%   Each data point (one subject x ROI mean) has measurement errors with SDs
%   sigma_R2p, sigma_QSM and sigma_MT. With the true values profiled out, the
%   weighted ODR minimizes
%
%     chi2(a,b,c) = sum_i (R2'_i - a*QSM_i - b*MT_i - c)^2 / s_i^2,
%     s_i^2       = sigma_R2p^2 + a^2*sigma_QSM^2 + b^2*sigma_MT^2
%
% Weights (stored in each test_data/ROI_mean_dataset*.mat)
%   sigma_R2p, sigma_QSM, sigma_MT : test-retest SD of ROI means from the
%   traveling-head data, pooled over DGM and WM ROIs (tissue 'All'); the same
%   sigmas are used for every data point and for both models.
%     - 3T: MPI-CBS protocol; sigma_QSM taken from 7T (no 3T QSM in the
%       traveling-head data)
%     - SNU (MTsat) and CSU (F): sigma_MT = 3T sigma_MT x OLS slope of the
%       dataset MT vs MPI-CBS MTsat ROI means (2.43 and 0.1055)
%     - 7T: sagittal-slab sessions (= ULiege protocol)
%   See sigma_info in each file.
%
% In dataset2 and dataset4, R2 was acquired with a slab that does not cover
% the whole brain, so R2' (= R2* - R2) is not available in part of the WM.
% WM ROIs outside or only partially covered by the R2 slab were therefore
% removed. Remaining missing values are stored as NaN and removed before
% fitting (see stack_data). dataset4 uses 4 DGM ROIs (no putamen).
%
% Standard errors and 95% confidence intervals of the parameters are
% obtained by a subject-level (cluster) bootstrap.
%
% Requirements: base MATLAB only (fminsearch). No toolbox needed.
%
% Expected point estimates (Dr,para in Hz/ppm, 2D -> 3D):
%   dataset1 (SNU)     :  87.1 ->  52.4
%   dataset2 (MPI-CBS) :  81.9 ->  49.0
%   dataset3 (CSU)     :  90.9 ->  60.8
%   dataset4 (ULiege)  : 266.8 -> 202.3
%
% Author: Taechang Kim (@ Seoul National University)

clear; clc;

%% User settings
% Subject-wise ROI mean data (.mat). Available datasets:
%   test_data/ROI_mean_dataset1.mat   (SNU,     3T, MTsat)
%   test_data/ROI_mean_dataset2.mat   (MPI-CBS, 3T, MTsat; fewer WM ROIs, R2 slab)
%   test_data/ROI_mean_dataset3.mat   (CSU,     3T, F)
%   test_data/ROI_mean_dataset4.mat   (ULiege,  7T, MTsat; fewer WM ROIs, R2 slab)
data_path = fullfile('test_data', 'ROI_mean_dataset1.mat');

% Number of bootstrap resamples and random seed (for reproducibility)
n_boot = 2000;
seed   = 42;

%% Load data
% Each file contains
%   QSM_mean, R2p_mean, MT_mean     : [N_subject x N_ROI] ROI mean values
%                                     (QSM in ppm, R2' in Hz, MT in a.u.)
%   ROI_index                       : [1 x N_ROI] original ROI numbers
%   n_dgm                           : number of DGM ROIs (columns 1:n_dgm)
%   sigma_R2p, sigma_QSM, sigma_MT  : measurement-error SDs (weights)
%   dataset_name, sigma_info        : description of the dataset and weights
S = load(data_path);

sig = [S.sigma_R2p, S.sigma_QSM, S.sigma_MT];

% 2D model uses the DGM ROIs; 3D model uses all ROIs (DGM + WM)
rois_2d = 1:S.n_dgm;
rois_3d = 1:size(S.QSM_mean, 2);

fprintf('Data: %s (%s)\n', data_path, S.dataset_name);
fprintf('  %d subjects | 2D ROIs: %s | 3D ROIs: %s\n', ...
        size(S.QSM_mean, 1), mat2str(S.ROI_index(rois_2d)), ...
        mat2str(S.ROI_index(rois_3d)));
fprintf('  Weights: sigma_R2p = %.4g Hz, sigma_QSM = %.4g ppm, sigma_MT = %.4g a.u.\n', sig);

%% Weighted ODR fitting
out = wodr_fit_bootstrap(S.QSM_mean, S.R2p_mean, S.MT_mean, sig, ...
                         rois_2d, rois_3d, n_boot, seed);


%% ========================================================================
%  Local functions
%  ========================================================================

function out = wodr_fit_bootstrap(QSM_mean, R2p_mean, MT_mean, sig, ...
                                  rois_2d, rois_3d, n_boot, seed)
% Weighted ODR for
%   2D model: R2' = a*QSM + c
%   3D model: R2' = a*QSM + b*MT + c
% with subject-level (cluster) bootstrap standard errors.
%
% Output (struct)
%   out.m2d / out.m3d with fields
%     beta    : parameter estimates ([a c] for 2D, [a b c] for 3D)
%     chi2_red: reduced chi^2 of the fit (chi2 / (N - N_param))
%     SE_boot : bootstrap standard errors
%     CI_boot : bootstrap 95% percentile CI ([N_param x 2], [lower upper])
%   out.change_pct    : 100 * (a_3D / a_2D - 1)
%   out.change_CI_pct : paired bootstrap 95% CI of change_pct

    rng(seed);
    subjects = (1:size(QSM_mean, 1)).';

    % ---------- Fit to all subjects ----------
    [x1, y1]     = stack_data(QSM_mean, R2p_mean, [],      subjects, rois_2d);
    [x2, y2, f2] = stack_data(QSM_mean, R2p_mean, MT_mean, subjects, rois_3d);

    [p1, chi1] = fit_wodr(x1, y1, [], sig, []);
    [p2, chi2] = fit_wodr(x2, y2, f2, sig, []);

    % ---------- Subject-level (cluster) bootstrap ----------
    % Subjects are resampled with replacement, and all ROIs of a resampled
    % subject are kept together. Both models are fitted on the same
    % resample, so the change between them is a paired estimate.
    % The full-data estimate is used as the initial guess.
    nS = numel(subjects);
    boots1 = nan(n_boot, 2);   % [a c]
    boots2 = nan(n_boot, 3);   % [a b c]

    for b = 1:n_boot
        Sb = subjects(randi(nS, nS, 1));

        [x1b, y1b]      = stack_data(QSM_mean, R2p_mean, [],      Sb, rois_2d);
        [x2b, y2b, f2b] = stack_data(QSM_mean, R2p_mean, MT_mean, Sb, rois_3d);

        boots1(b,:) = fit_wodr(x1b, y1b, [],  sig, p1(1));
        boots2(b,:) = fit_wodr(x2b, y2b, f2b, sig, p2(1:2));
    end

    ok     = all(isfinite(boots1), 2) & all(isfinite(boots2), 2);
    boots1 = boots1(ok, :);
    boots2 = boots2(ok, :);

    % ---------- Package results ----------
    out.m2d.beta     = p1(:);
    out.m2d.chi2_red = chi1 / (numel(x1) - 2);
    out.m2d.SE_boot  = std(boots1, 0, 1).';
    out.m2d.CI_boot  = pct(boots1, [2.5 97.5]).';    % [2 x 2]

    out.m3d.beta     = p2(:);
    out.m3d.chi2_red = chi2 / (numel(x2) - 3);
    out.m3d.SE_boot  = std(boots2, 0, 1).';
    out.m3d.CI_boot  = pct(boots2, [2.5 97.5]).';    % [3 x 2]

    out.change_pct    = 100 * (p2(1) / p1(1) - 1);
    out.change_CI_pct = pct(100 * (boots2(:,1) ./ boots1(:,1) - 1), [2.5 97.5]);
    out.n_boot_valid  = sum(ok);

    % ---------- Report ----------
    fprintf('\n2D model (linear)  R2'' = a*QSM + c  (weighted ODR, reduced chi^2 = %.2f)\n', out.m2d.chi2_red);
    disp_row('a', out.m2d, 1);
    disp_row('c', out.m2d, 2);

    fprintf('\n3D model (planar)  R2'' = a*QSM + b*MT + c  (weighted ODR, reduced chi^2 = %.2f)\n', out.m3d.chi2_red);
    disp_row('a', out.m3d, 1);
    disp_row('b', out.m3d, 2);
    disp_row('c', out.m3d, 3);

    fprintf('\nChange of a (3D vs 2D): %+.1f%%  95%% CI_boot = [%+.1f, %+.1f]\n', ...
        out.change_pct, out.change_CI_pct(1), out.change_CI_pct(2));
    fprintf('(%d of %d bootstrap resamples valid)\n\n', out.n_boot_valid, n_boot);
end

function [x, y, f] = stack_data(QSM_mean, R2p_mean, MT_mean, subjects, rois)
% Vectorize the ROI mean values of the selected subjects and ROIs, and
% remove missing (non-finite) entries.
    x = reshape(QSM_mean(subjects, rois), [], 1);
    y = reshape(R2p_mean(subjects, rois), [], 1);
    if isempty(MT_mean)
        f = [];
        ok = isfinite(x) & isfinite(y);
    else
        f = reshape(MT_mean(subjects, rois), [], 1);
        ok = isfinite(x) & isfinite(y) & isfinite(f);
        f = f(ok);
    end
    x = x(ok);
    y = y(ok);
end

function [p, chi2] = fit_wodr(x, y, f, sig, q0)
% Weighted ODR fit of y = a*x + c (f empty) or y = a*x + b*f + c.
%   sig = [sigma_y, sigma_x, sigma_f]; q0 = initial [a] or [a b]
%   (OLS solution if empty). Returns p = [a c] or [a b c] and chi^2.
    use_f = ~isempty(f);
    if use_f, A = [x, f, ones(size(x))]; else, A = [x, ones(size(x))]; f = zeros(size(x)); end
    if isempty(q0)
        q = A \ y;
        q0 = q(1:(1 + use_f)).';
    end
    opt = optimset('TolX', 1e-8, 'TolFun', 1e-12, 'MaxIter', 4000, ...
                   'MaxFunEvals', 8000, 'Display', 'off');
    q = fminsearch(@(q) profiled_chi2(q, x, y, f, sig, use_f), q0, opt);
    [chi2, c] = profiled_chi2(q, x, y, f, sig, use_f);
    p = [q, c];
end

function [chi2, c] = profiled_chi2(q, x, y, f, sig, use_f)
% chi^2 of the weighted ODR with the intercept c profiled out (closed form).
    a = q(1);
    if use_f, b = q(2); else, b = 0; end
    s2 = sig(1)^2 + a^2 * sig(2)^2 + b^2 * sig(3)^2 * use_f;   % same for all points
    e  = y - a * x - b * f;
    c  = mean(e);                       % weighted mean residual (equal weights)
    chi2 = sum((e - c).^2) / s2;
end

function P = pct(X, p)
% Percentiles of the columns of X (linear interpolation, as prctile).
    X = sort(X, 1); n = size(X, 1);
    r = p(:) / 100 * n + 0.5;                    % prctile's rank definition
    r = min(max(r, 1), n);
    lo = floor(r); hi = ceil(r); w = r - lo;
    P = X(lo, :) .* (1 - w) + X(hi, :) .* w;     % [numel(p) x N_col]
end

function disp_row(name, m, k)
% Print the k-th parameter of model result m.
    fprintf('  %-2s = % .6g  | SE_boot = % .3g  95%% CI_boot = [% .3g, % .3g]\n', ...
        name, m.beta(k), m.SE_boot(k), m.CI_boot(k,1), m.CI_boot(k,2));
end
