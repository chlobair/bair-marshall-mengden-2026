function data = fpProcessSession(rawPath, annPath, S)
%FPPROCESSSESSION  One recording: sync to video, dF/F, z-score, behavior.
%
%   data = fpProcessSession(rawPath, annPath, S)
%
%   rawPath  TDT block folder, or .mat with sig/iso/trig/sr (see fpLoadRaw)
%   annPath  behavior annotator CSV scored from the session video
%   S        processing settings (see run_photometry.m)
%
%   Every time in data is in video seconds, the clock the behavior was
%   scored on. Behaviors are in data.beh, and TTL pulses detected on the
%   trigger input are added there as one more behavior (S.ttlName), so
%   scored and hardware-triggered events are aligned the same way.

[sig, iso, trig, sr] = fpLoadRaw(rawPath, S.streams);
if ~isempty(S.sr), sr = S.sr; end

%% behavior
[beh, behTable] = loadAnnotatorCSV(annPath, ...
    'Scale', S.annotationScale, 'Offset', S.annotationOffset, ...
    'Merge', S.mergeBouts, 'MergeGap', S.mergeGap, 'MergeWhich', S.mergeBehaviors, ...
    'MinDur', S.minBoutDur, 'MinDurWhich', S.minDurBehaviors, 'Verbose', S.verbose);
for c = 1:size(S.combine, 1)
    beh = combineBehaviors(beh, S.combine{c, 1}, S.combine{c, 2}, S.combineGap);
end

%% LED sync: photometry sample of LED onset = video time of the scored LED onset
syncField = matlab.lang.makeValidName(S.syncBehavior);
if ~isfield(beh, syncField)
    error('fpProcessSession:noSync', ['%s has no "%s" bout. Score the frame the ' ...
        'LED comes on; it ties the photometry to the video.'], annPath, S.syncBehavior);
end
ledVideo = beh.(syncField).start(1);
[ledSample, ledInfo] = findLEDonset(sig, sr, 'Method', S.ledMethod, ...
    'Frac', S.ledFrac, 'Thresh', S.ledThresh, 'Manual', S.ledManual);

% sample i is at video time ledVideo + (i - ledSample + 1) / sr
toVideo = @(i) ledVideo + (i - ledSample + 1) / sr;

%% analysis window: LED onset to the end of light, minus the first S.trimStart s
lastSample = find(sig > S.tailThresh, 1, 'last');
first = ledSample + max(1, floor(S.trimStart * sr)) - 1;
keep  = (first:lastSample)';
t     = toVideo(keep);
sigC  = sig(keep);
isoC  = iso(keep);

%% dF/F
w = 2 * floor(S.smoothSec * sr / 2) + 1;
F490 = movmean(sigC, w);
F405 = movmean(isoC, w);

mask = [];
if S.maskDropout
    m490 = fpMaskDropout(sigC, sr, 'Frac', S.dropoutFrac, 'Margin', S.dropoutMargin, 'Verbose', S.verbose);
    m405 = fpMaskDropout(isoC, sr, 'Frac', S.dropoutFrac, 'Margin', S.dropoutMargin, 'Verbose', S.verbose);
    if strcmpi(S.dffMethod, 'baselineFit')
        mask = m490;                         % the isosbestic channel is not used
    else
        mask = m490 | m405;
    end
end
[dff, qc] = fpDFF(F490, F405, sr, 'Method', S.dffMethod, ...
    'PolyOrder', S.dffPolyOrder, 'Mask', mask);
if ~isempty(qc.warning)
    warning('fpProcessSession:isosbestic', '%s: %s', rawPath, qc.warning);
end

%% z-score
good = ~isnan(dff);
switch lower(S.zMethod)
    case 'wholetrace'
        zWin = [t(1) t(end)];
    case 'window'                            % relative to the first S.zAnchor
        a = matlab.lang.makeValidName(S.zAnchor);
        if isfield(beh, a)
            zWin = beh.(a).start(1) + S.zWindow;
        else
            warning('fpProcessSession:noAnchor', ['"%s" not scored in %s; ' ...
                'z-scored over the whole trace instead.'], S.zAnchor, annPath);
            zWin = [t(1) t(end)];
        end
    case 'fixedwindow'                       % video seconds
        zWin = S.zWindow;
    otherwise
        error('Unknown S.zMethod: %s', S.zMethod);
end
zWin = [max(zWin(1), t(1)), min(zWin(2), t(end))];
bIdx = t >= zWin(1) & t <= zWin(2) & good;
if nnz(bIdx) < sr
    warning('fpProcessSession:zWindow', ['Under 1 s of usable baseline in ' ...
        '%.1f-%.1f s; z-scored over the whole trace instead.'], zWin);
    bIdx = good;
    zWin = [t(1) t(end)];
end
z = (dff - mean(dff(bIdx))) ./ std(dff(bIdx));

%% TTL pulses on the trigger input, in video time
ttl = struct('start', [], 'stop', []);
if ~isempty(S.ttlThresh)
    hi = trig > S.ttlThresh;
    on  = find(hi & ~[false; hi(1:end-1)]);
    off = find(~hi & [false; hi(1:end-1)]) - 1;
    if ~isempty(on)
        % debounce: ignore re-crossings within S.ttlRefractory of the last pulse
        k = [true; diff(on) / sr > S.ttlRefractory];
        on = on(k);
        stop = nan(size(on));
        for i = 1:numel(on)
            j = off(find(off >= on(i), 1));
            if ~isempty(j), stop(i) = j; else, stop(i) = numel(trig); end
        end
        ttl.start = toVideo(on);
        ttl.stop  = toVideo(stop);
        f = matlab.lang.makeValidName(S.ttlName);
        beh.(f) = struct('start', ttl.start, 'stop', ttl.stop, ...
            'dur', ttl.stop - ttl.start, 'n', numel(on), 'name', S.ttlName);
    end
end

%% output
data = struct();
data.rawFile        = rawPath;
data.annotationFile = annPath;
data.sr      = sr;
data.t       = t;
data.sig     = sigC;
data.iso     = isoC;
data.F0      = qc.F0;
data.dff     = dff;
data.z       = z;
data.zWindow = zWin;
data.dffQC   = rmfield(qc, 'F0');
data.sync    = struct('ledVideo', ledVideo, 'ledSample', ledSample, 'led', ledInfo);
data.beh     = beh;
data.behTable = behTable;
data.ttl     = ttl;
data.settings = S;

fprintf('  %s: %.1f min, dF/F by %s, %d TTL pulse(s)\n', rawPath, ...
    (t(end) - t(1)) / 60, qc.method, numel(ttl.start));

if S.plot
    fpPlotSession(data, S.plotBehaviors);
end
end
