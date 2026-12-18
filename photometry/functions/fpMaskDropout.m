function [mask, runs] = fpMaskDropout(ch, sr, varargin)
%FPMASKDROPOUT  Flag samples where an LED channel dropped out.
%
%   [mask, runs] = fpMaskDropout(ch, sr, 'Name', value, ...)
%
%   A dropout sends the channel to near zero. Those samples are meaningless,
%   and if left in they also distort the isosbestic regression for the whole
%   recording, so fpDFF fits on unmasked samples only.
%
% OPTIONS
%   'Frac'    fraction of the typical on-level below which a sample counts
%             as dropped. Default 0.5.
%   'Margin'  seconds added either side of each run, to cover the smoothing
%             filter's spread. Default 0.25.
%   'MinDur'  ignore runs shorter than this (s). Default 0.01.
%   'Verbose' print what was found. Default true.

p = inputParser;
p.addParameter('Frac',    0.5,  @(x) isnumeric(x) && isscalar(x));
p.addParameter('Margin',  0.25, @(x) isnumeric(x) && isscalar(x));
p.addParameter('MinDur',  0.01, @(x) isnumeric(x) && isscalar(x));
p.addParameter('Verbose', true, @(x) islogical(x) || isnumeric(x));
p.parse(varargin{:});
opt = p.Results;

ch = ch(:);
n  = numel(ch);

% on-level from the upper part of the distribution, so a dropout cannot drag it down
srt     = sort(ch);
onLevel = median(srt(max(1, round(0.6 * n)):end));
raw     = ch < opt.Frac * onLevel;

dm     = diff([false; raw; false]);
starts = find(dm == 1);
stops  = find(dm == -1) - 1;

runs = struct('startSec', {}, 'stopSec', {}, 'durSec', {});
mask = false(n, 1);
marg = round(opt.Margin * sr);
for k = 1:numel(starts)
    durSec = (stops(k) - starts(k) + 1) / sr;
    if durSec < opt.MinDur, continue; end
    runs(end+1) = struct('startSec', starts(k) / sr, 'stopSec', stops(k) / sr, ...
        'durSec', durSec); %#ok<AGROW>
    mask(max(1, starts(k) - marg) : min(n, stops(k) + marg)) = true;
end

if opt.Verbose && ~isempty(runs)
    fprintf('  dropout: %d run(s), %.2f%% of samples masked\n', numel(runs), mean(mask) * 100);
end
end
