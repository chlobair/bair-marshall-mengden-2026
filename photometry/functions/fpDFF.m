function [df, qc] = fpDFF(F490, F405, sr, varargin)
%FPDFF  dF/F from the smoothed signal and isosbestic channels.
%
%   [df, qc] = fpDFF(F490, F405, sr, 'Name', value, ...)
%
%   'isosbestic'  regress the isosbestic channel onto the signal channel and
%                 use the fit as F0                                [default]
%   'baselineFit' ignore the isosbestic channel; F0 is a low-order polynomial
%                 fit to the signal over time
%   'auto'        isosbestic, falling back to baselineFit when the
%                 isosbestic channel fails the checks below
%
%   The checks are returned in qc so a failing isosbestic channel is visible:
%     qc.r        correlation of the two channels (dominated by bleaching)
%     qc.rFast    the same after removing everything slower than 30 s, i.e.
%                 whether the isosbestic channel tracks fast artefacts
%     qc.slope    regression slope
%     qc.dropout  fraction of isosbestic samples near zero
%
% OPTIONS
%   'Method'      see above
%   'PolyOrder'   order for 'baselineFit'. Default 2.
%   'MinR'        correlation below which the isosbestic fit fails. Default 0.3.
%   'MaxDropout'  fraction of near-zero isosbestic samples above which it
%                 fails. Default 0.05.
%   'Mask'        logical, samples to leave out of every fit (fpMaskDropout)
%   'MaskOutput'  value of df at masked samples: 'nan' (default), 'interp', 'keep'

p = inputParser;
p.addParameter('Method',     'isosbestic', @(x) any(strcmpi(x, {'isosbestic', 'baselineFit', 'auto'})));
p.addParameter('PolyOrder',  2,    @(x) isnumeric(x) && isscalar(x));
p.addParameter('MinR',       0.3,  @(x) isnumeric(x) && isscalar(x));
p.addParameter('MaxDropout', 0.05, @(x) isnumeric(x) && isscalar(x));
p.addParameter('Mask',       [],   @(x) isempty(x) || islogical(x) || isnumeric(x));
p.addParameter('MaskOutput', 'nan', @(x) any(strcmpi(x, {'nan', 'interp', 'keep'})));
p.parse(varargin{:});
opt = p.Results;

F490 = F490(:);
F405 = F405(:);

if isempty(opt.Mask)
    mask = false(size(F490));
else
    mask = logical(opt.Mask(:));
end
good = ~mask;
if nnz(good) < 100
    error('fpDFF:allMasked', 'Only %d unmasked samples; nothing to fit.', nnz(good));
end

% ---- checks on the isosbestic channel ------------------------------------
rmat = corrcoef(F405(good), F490(good));
qc.r = rmat(1, 2);

dec  = max(1, round(sr / 50));                  % ~50 Hz is enough for this
d405 = F405(1:dec:end);
d490 = F490(1:dec:end);
kHP  = 2 * floor(15 * sr / dec) + 1;
if kHP < numel(d490) && numel(d490) > 100
    hp4 = d405 - movmean(d405, kHP);
    hp9 = d490 - movmean(d490, kHP);
    dgood = good(1:dec:end);
    rf = corrcoef(hp4(dgood), hp9(dgood));
    qc.rFast = rf(1, 2);
else
    qc.rFast = NaN;
end

bls = polyfit(F405(good), F490(good), 1);
qc.slope = bls(1);

srt = sort(F405(~isnan(F405)));
onLevel = median(srt(srt > srt(max(1, round(0.6 * numel(srt))))));
qc.dropout = mean(F405 < 0.2 * onLevel);

qc.isosbesticOK = qc.r >= opt.MinR && qc.dropout <= opt.MaxDropout;
qc.warning = '';
if ~qc.isosbesticOK
    qc.warning = sprintf(['isosbestic channel unreliable (r = %+.2f, %.1f%% near ' ...
        'zero)'], qc.r, qc.dropout * 100);
end

% ---- dF/F ----------------------------------------------------------------
method = lower(opt.Method);
if strcmp(method, 'auto')
    if qc.isosbesticOK, method = 'isosbestic'; else, method = 'baselinefit'; end
end

switch method
    case 'isosbestic'
        F0 = bls(1) .* F405 + bls(2);
        qc.method = 'isosbestic';
    case 'baselinefit'
        t  = (0:numel(F490) - 1)' / sr;
        pb = polyfit(t(good), F490(good), opt.PolyOrder);
        F0 = polyval(pb, t);
        qc.method = sprintf('baselineFit (order %d)', opt.PolyOrder);
end
df = (F490 - F0) ./ F0;
qc.F0 = F0;

if any(mask)
    switch lower(opt.MaskOutput)
        case 'nan'
            df(mask) = NaN;
        case 'interp'
            i = (1:numel(df))';
            df(mask) = interp1(i(good), df(good), i(mask), 'linear', 'extrap');
    end
end
qc.mask = mask;
end
