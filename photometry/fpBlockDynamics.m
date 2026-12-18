function R = fpBlockDynamics(sessions, procDir, K, outDir)
%FPBLOCKDYNAMICS  Does the response on one presentation predict behavior on the next?
%
%   R = fpBlockDynamics(sessions, procDir, K, outDir)
%
%   Each session is split into presentations (blocks), each running from
%   K.blockOpen (e.g. stimulus placed in the cage) to the next K.blockClose
%   (stimulus removed). For every block:
%     latency   time from the block opening to the first K.latencyBehavior
%     response  the photometry response to the K.responseBehavior bouts in
%               that block, summarised over bouts as K.summary
%   The response in block k is paired with the latency in block k+1 of the
%   same session, and the pairs are correlated (Pearson). The block values
%   are also averaged per mouse and condition and correlated across mice.
%
%   Outputs in outDir: blocks.csv, pairs.csv, mouse_averages.csv,
%   correlations.csv and block_dynamics.mat.

sessions = sessions(sessions.included & ismember(sessions.condition, K.conditions), :);
if ~isfolder(outDir), mkdir(outDir); end

%% blocks
blk = struct('session', {}, 'mouse', {}, 'condition', {}, 'start', {}, 'dur', {}, ...
    'latency', {}, 'censored', {}, 'nBouts', {}, 'peak', {}, 'meanResp', {}, 'deltaZ', {});

for r = 1:height(sessions)
    L = load(fullfile(procDir, [sessions.session{r} '_processed.mat']));
    D = L.data;
    beh = D.beh;
    sig = D.(K.signal);
    fo = matlab.lang.makeValidName(K.blockOpen);
    fc = matlab.lang.makeValidName(K.blockClose);
    if ~isfield(beh, fo) || ~isfield(beh, fc), continue; end
    opens  = sort(beh.(fo).start(:));
    closes = sort(beh.(fc).start(:));

    for q = 1:numel(opens)
        t0 = opens(q);
        t1 = closes(find(closes > t0, 1));
        if isempty(t1) || any(opens > t0 & opens < t1), continue; end
        if t1 - t0 < K.minBlockDur, continue; end
        if containsAny(beh, K.skipBlocksWith, t0, t1), continue; end

        b = struct('session', sessions.session{r}, 'mouse', sessions.mouse{r}, ...
            'condition', sessions.condition{r}, 'start', t0, 'dur', t1 - t0, ...
            'latency', NaN, 'censored', false, 'nBouts', 0, ...
            'peak', nanSummary(), 'meanResp', nanSummary(), 'deltaZ', nanSummary());

        % latency to the first qualifying bout of K.latencyBehavior
        fl = matlab.lang.makeValidName(K.latencyBehavior);
        if isfield(beh, fl)
            lt = beh.(fl).start(beh.(fl).dur >= K.minAlignDur);
            lt = lt(lt >= t0 & lt <= t1);
            if ~isempty(lt)
                b.latency = lt(1) - t0;
                if b.latency < K.minLatency, b.latency = NaN; end
            else
                b.censored = true;               % no approach in this block
                switch lower(K.censorMode)
                    case 'blockduration', b.latency = t1 - t0;
                    case 'fixed',         b.latency = K.censorValue;
                    case 'drop',          b.latency = NaN;
                end
                if t1 - t0 < K.minOpportunity, b.latency = NaN; end
            end
        end

        % response to the K.responseBehavior bouts in the block
        fr = matlab.lang.makeValidName(K.responseBehavior);
        if isfield(beh, fr)
            ok = beh.(fr).start >= t0 & beh.(fr).start <= t1 & beh.(fr).dur >= K.minAlignDur;
            evT = beh.(fr).start(ok);
            [tr, tVec] = fpAlignedTraces(sig, D.t, evT, K.traceWin, 'SampleRate', D.sr);
            if ~isempty(tr)
                rIdx = tVec >= K.responseWin(1) & tVec <= K.responseWin(2);
                pIdx = tVec >= K.preWin(1) & tVec <= K.preWin(2);
                pk = max(tr(rIdx, :), [], 1)';
                mr = mean(tr(rIdx, :), 1)';
                dz = mr - mean(tr(pIdx, :), 1)';
                keep = pk >= K.minBoutPeak;           % bouts with a response at all
                pk = pk(keep); mr = mr(keep); dz = dz(keep);
                b.nBouts = numel(pk);
                if ~isempty(pk) && mean(pk) >= K.minBlockResponse
                    b.peak = summarise(pk); b.meanResp = summarise(mr); b.deltaZ = summarise(dz);
                else
                    b.nBouts = 0;
                end
            end
        end
        blk(end+1) = b; %#ok<AGROW>
    end
end
if isempty(blk), error('fpBlockDynamics:noBlocks', 'No blocks found.'); end

%% response in block k with latency in block k+1
val = @(b) b.(K.metric).(K.summary);
pr = struct('mouse', {}, 'condition', {}, 'response', {}, 'nextLatency', {});
for s = unique({blk.session}, 'stable')
    ix = find(strcmp({blk.session}, s{1}));
    [~, o] = sort([blk(ix).start]);
    ix = ix(o);
    for q = 1:numel(ix) - 1
        a = blk(ix(q)); nxt = blk(ix(q + 1));
        if a.nBouts == 0 || isnan(nxt.latency) || isnan(val(a)), continue; end
        pr(end+1) = struct('mouse', a.mouse, 'condition', a.condition, ...
            'response', val(a), 'nextLatency', nxt.latency); %#ok<AGROW>
    end
end

%% one point per mouse per condition
key = strcat({blk.mouse}, '|', {blk.condition});
uk = unique(key, 'stable');
pm = struct('mouse', {}, 'condition', {}, 'response', {}, 'latency', {}, 'nBlocks', {});
for u = 1:numel(uk)
    m = strcmp(key, uk{u});
    v = arrayfun(val, blk(m));
    l = [blk(m).latency];
    pm(end+1) = struct('mouse', blk(find(m, 1)).mouse, 'condition', blk(find(m, 1)).condition, ...
        'response', mean(v(~isnan(v))), 'latency', mean(l(~isnan(l))), 'nBlocks', nnz(m)); %#ok<AGROW>
end

%% correlations
cr = table();
views = [{'all'}, K.conditions];
for v = 1:numel(views)
    if strcmp(views{v}, 'all'), sel = true(1, numel(pr)); else, sel = strcmp({pr.condition}, views{v}); end
    cr = [cr; corrRow('response(k) vs latency(k+1)', views{v}, [pr(sel).response], [pr(sel).nextLatency])]; %#ok<AGROW>
end
cr = [cr; corrRow('mouse averages', 'all', [pm.response], [pm.latency])];

%% write
T = struct2table(rmfield(blk, {'peak', 'meanResp', 'deltaZ'}));
T.(sprintf('%s_%s', K.metric, K.summary)) = arrayfun(val, blk)';
writetable(T, fullfile(outDir, 'blocks.csv'));
writetable(struct2table(pr), fullfile(outDir, 'pairs.csv'));
writetable(struct2table(pm), fullfile(outDir, 'mouse_averages.csv'));
writetable(cr, fullfile(outDir, 'correlations.csv'));
R = struct('settings', K, 'blocks', blk, 'pairs', pr, 'mouseAverages', pm, 'correlations', cr);
save(fullfile(outDir, 'block_dynamics.mat'), 'R');
disp(cr);

if K.plot
    figure('Color', 'w', 'Position', [80 80 900 400]);
    subplot(1, 2, 1);
    scatter([pr.response], [pr.nextLatency], 20, 'filled');
    xlabel(sprintf('%s (%s), block k', K.metric, K.summary)); ylabel('latency, block k+1 (s)');
    box off;
    subplot(1, 2, 2);
    scatter([pm.response], [pm.latency], 30, 'filled');
    xlabel(sprintf('mean %s per mouse', K.metric)); ylabel('mean latency (s)');
    box off;
end
end


%% ------------------------------------------------------------------------

function tf = containsAny(beh, names, t0, t1)
tf = false;
for k = 1:numel(names)
    f = matlab.lang.makeValidName(names{k});
    if isfield(beh, f) && any(beh.(f).start >= t0 & beh.(f).start <= t1)
        tf = true; return;
    end
end
end


function s = summarise(x)
s = struct('first', x(1), 'mean', mean(x), 'max', max(x));
end


function s = nanSummary()
s = struct('first', NaN, 'mean', NaN, 'max', NaN);
end


function row = corrRow(what, view, x, y)
ok = ~isnan(x) & ~isnan(y);
x = x(ok); y = y(ok); n = numel(x);
r = NaN; p = NaN;
if n >= 3
    c = corrcoef(x, y); r = c(1, 2);
    t = r * sqrt((n - 2) / (1 - r^2));
    p = betainc((n - 2) / (n - 2 + t^2), (n - 2) / 2, 0.5);
end
row = table(string(what), string(view), n, r, p, ...
    'VariableNames', {'comparison', 'condition', 'n', 'pearson_r', 'p'});
end
