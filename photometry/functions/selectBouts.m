function [sel, clusterId] = selectBouts(startT, stopT, varargin)
%SELECTBOUTS  Group bouts into clusters and keep one per cluster.
%
%   [sel, clusterId] = selectBouts(startT, stopT, 'Mode', m, 'Gap', g, 'GapRef', r)
%
%   Bouts separated by more than 'Gap' seconds start a new cluster, so one
%   visit scored as several short bouts (or one train of TTL pulses) counts
%   once.
%
%   sel        logical into the input, true for the bouts kept
%   clusterId  cluster number of every input bout
%
% OPTIONS
%   'Mode'    'all', 'first' (default) or 'last' bout of each cluster
%   'Gap'     seconds of separation that starts a new cluster. Default 5.
%   'GapRef'  'stop' (default): gap from the latest offset so far to the next
%             onset. 'start': onset to onset.

p = inputParser;
p.addParameter('Mode',   'first', @(x) any(strcmpi(x, {'all', 'first', 'last'})));
p.addParameter('Gap',    5,       @(x) isnumeric(x) && isscalar(x) && x >= 0);
p.addParameter('GapRef', 'stop',  @(x) any(strcmpi(x, {'stop', 'start'})));
p.parse(varargin{:});
opt = p.Results;

startT = startT(:);
if isempty(stopT), stopT = startT; end
stopT = stopT(:);

n = numel(startT);
sel = false(n, 1);
clusterId = zeros(n, 1);
if n == 0, return; end

[s, ord] = sort(startT);
e = stopT(ord);

cid = ones(n, 1);
running = e(1);
for i = 2:n
    if strcmpi(opt.GapRef, 'stop')
        gap = s(i) - running;
    else
        gap = s(i) - s(i-1);
    end
    if gap > opt.Gap
        cid(i) = cid(i-1) + 1;
        running = e(i);
    else
        cid(i) = cid(i-1);
        running = max(running, e(i));
    end
end
clusterId(ord) = cid;

keepSorted = false(n, 1);
for c = 1:max(cid)
    m = find(cid == c);
    switch lower(opt.Mode)
        case 'all',   keepSorted(m)      = true;
        case 'first', keepSorted(m(1))   = true;
        case 'last',  keepSorted(m(end)) = true;
    end
end
sel(ord) = keepSorted;
end
