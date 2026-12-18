function [idx, info] = findLEDonset(sig, sr, varargin)
%FINDLEDONSET  Sample at which the excitation LED switches on.
%
%   [idx, info] = findLEDonset(sig, sr, 'Name', value, ...)
%
%   The recording starts dark. The onset is where the signal channel first
%   crosses a fraction of the step it makes as it leaves the dark floor.
%   The step is measured just after the departure, not at the eventual
%   plateau, because the level can keep creeping up for seconds afterwards.
%
% OPTIONS
%   'Method'      'localFrac' (default), 'thresh' or 'manual'
%   'Frac'        fraction of the local step height. Default 0.5.
%   'Thresh'      absolute level, for 'thresh'
%   'Manual'      sample index, for 'manual'
%   'BaselineSec' seconds at the start used as the dark floor. Default 1.
%   'NoiseK'      robust SDs above the floor that count as leaving it. Default 20.
%   'StepWin'     [a b] s after the departure used for the step height.
%                 Default [0.05 0.55].

p = inputParser;
p.addParameter('Method',      'localFrac', @(x) any(strcmpi(x, {'localFrac', 'thresh', 'manual'})));
p.addParameter('Frac',        0.5,   @(x) isnumeric(x) && isscalar(x));
p.addParameter('Thresh',      [],    @(x) isempty(x) || isscalar(x));
p.addParameter('Manual',      [],    @(x) isempty(x) || isscalar(x));
p.addParameter('BaselineSec', 1,     @(x) isnumeric(x) && isscalar(x));
p.addParameter('NoiseK',      20,    @(x) isnumeric(x) && isscalar(x));
p.addParameter('StepWin',     [0.05 0.55], @(x) numel(x) == 2);
p.parse(varargin{:});
opt = p.Results;

sig = sig(:);
n   = numel(sig);

if strcmpi(opt.Method, 'manual')
    assert(~isempty(opt.Manual), 'Set ''Manual'' to use method ''manual''.');
    idx = opt.Manual;
    info = struct('method', 'manual', 'chosen', idx);
    return;
end

% dark floor and its robust noise
nBase = max(100, min(round(opt.BaselineSec * sr), floor(n / 10)));
base  = median(sig(1:nBase));
noise = max(median(abs(sig(1:nBase) - base)) * 1.4826, eps);

coarse = find(sig > base + opt.NoiseK * noise, 1, 'first');
if isempty(coarse)
    error('findLEDonset:noOnset', ['The signal never rises above its starting ' ...
        'level; the LED may have been on before recording started. Give the ' ...
        'onset with ''Method'', ''manual''.']);
end

w1 = min(n, coarse + round(opt.StepWin(1) * sr));
w2 = min(n, coarse + round(opt.StepWin(2) * sr));
localLevel = median(sig(w1:w2));
if localLevel <= base + opt.NoiseK * noise
    error('findLEDonset:noStep', ['Departure from the dark floor at sample %d ' ...
        'but no sustained step after it.'], coarse);
end

switch lower(opt.Method)
    case 'localfrac'
        idx = find(sig > base + opt.Frac * (localLevel - base), 1, 'first');
    case 'thresh'
        idx = find(sig > opt.Thresh, 1, 'first');
        if isempty(idx)
            error('findLEDonset:threshNeverMet', 'The signal never exceeds %g.', opt.Thresh);
        end
end

if base > 0.2 * localLevel
    warning('findLEDonset:notDark', ['The trace starts at %.1f, close to the ' ...
        'post-onset level %.1f; it may not start dark.'], base, localLevel);
end

info = struct('method', opt.Method, 'chosen', idx, 'base', base, ...
    'noise', noise, 'coarse', coarse, 'localLevel', localLevel);
end
