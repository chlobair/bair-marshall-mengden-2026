function [traces, tVec, kept] = fpAlignedTraces(signal, t, eventTimes, win, varargin)
%FPALIGNEDTRACES  Event-aligned snippets of a continuous signal.
%
%   [traces, tVec, kept] = fpAlignedTraces(signal, t, eventTimes, win, ...)
%
%   signal      [N x 1] continuous signal (z-score, dF/F)
%   t           [N x 1] its time vector, same clock as eventTimes
%   eventTimes  [M x 1] event onsets
%   win         [pre post] seconds around each event, e.g. [-5 15]
%
%   traces      [nSamp x nKept], one column per event whose window fits in
%               the recording and contains no masked (NaN) samples
%   tVec        [nSamp x 1] time from the event
%   kept        logical into eventTimes
%
% OPTIONS
%   'Baseline'   [a b] s relative to the event; each event is corrected to
%                its own baseline. Default [] (none).
%   'BaseMode'   'subtract' (default) removes the baseline mean; 'zscore'
%                also divides by the baseline SD
%   'SampleRate' Hz. Pass it when traces from several recordings will be
%                averaged, so every recording gives the same number of
%                samples. Default: estimated from t.

p = inputParser;
p.addParameter('Baseline', [], @(x) isempty(x) || numel(x) == 2);
p.addParameter('BaseMode', 'subtract', @(x) any(strcmpi(x, {'subtract', 'zscore'})));
p.addParameter('SampleRate', [], @(x) isempty(x) || (isnumeric(x) && isscalar(x)));
p.parse(varargin{:});
opt = p.Results;

signal     = signal(:);
t          = t(:);
eventTimes = eventTimes(:);

if isempty(opt.SampleRate)
    sr = (numel(t) - 1) / (t(end) - t(1));
else
    sr = opt.SampleRate;
end
nPre = round(abs(win(1)) * sr);
nPst = round(abs(win(2)) * sr);
tVec = (-nPre:nPst)' / sr;

idx  = round((eventTimes - t(1)) * sr) + 1;
kept = idx - nPre >= 1 & idx + nPst <= numel(signal) & ~isnan(eventTimes);
for k = find(kept)'
    if any(isnan(signal(idx(k) - nPre : idx(k) + nPst)))
        kept(k) = false;
    end
end
idx = idx(kept);

traces = zeros(nPre + nPst + 1, numel(idx));
for k = 1:numel(idx)
    traces(:, k) = signal(idx(k) - nPre : idx(k) + nPst);
end

if ~isempty(opt.Baseline) && ~isempty(traces)
    bIdx = tVec >= opt.Baseline(1) & tVec <= opt.Baseline(2);
    mu = mean(traces(bIdx, :), 1);
    if strcmpi(opt.BaseMode, 'zscore')
        sd = std(traces(bIdx, :), 0, 1);
        sd(sd == 0) = 1;
        traces = (traces - mu) ./ sd;
    else
        traces = traces - mu;
    end
end
end
