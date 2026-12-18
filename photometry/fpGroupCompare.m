function R = fpGroupCompare(sessions, procDir, G, outDir)
%FPGROUPCOMPARE  Event-aligned responses, compared between conditions.
%
%   R = fpGroupCompare(sessions, procDir, G, outDir)
%
%   sessions  table from sessions.csv (session, mouse, condition, included)
%   procDir   folder of <session>_processed.mat files from fpProcessSession
%   G         settings (see run_photometry.m)
%   outDir    where the tables and results are written
%
%   For each behavior in G.behaviors, every selected event is cut from the
%   continuous signal and corrected to its own pre-event baseline. Events
%   are averaged within a recording, then across a mouse's recordings, so n
%   is mice. Each condition after the first is compared with the first.
%
%   With G.matchInstances, a second comparison uses the same number of
%   events from each mouse in both conditions, N = the smaller of its two
%   counts, taken evenly spaced ('spread'), from the start ('first') or at
%   random ('random').

sessions = sessions(sessions.included & ismember(sessions.condition, G.conditions), :);
if ~isfolder(outDir), mkdir(outDir); end
metrics = {'meanResp', 'peak', 'auc', 'peakLatency'};

%% events from each recording
rec = struct('condition', {}, 'mouse', {}, 'order', {}, 'behavior', {}, ...
    'traces', {}, 'tVec', {}, 'evTime', {}, 'evDur', {}, 'evResp', {}, 'vals', {});

for r = 1:height(sessions)
    L = load(fullfile(procDir, [sessions.session{r} '_processed.mat']));
    D = L.data;
    sig = D.(G.signal);

    for b = 1:numel(G.behaviors)
        bf = matlab.lang.makeValidName(G.behaviors{b});
        if ~isfield(D.beh, bf) || D.beh.(bf).n == 0, continue; end
        st = D.beh.(bf).start(:);
        sp = D.beh.(bf).stop(:);
        du = D.beh.(bf).dur(:);

        % short bouts make poor alignment points
        if G.minAlignDur > 0 && ~ismember(G.behaviors{b}, G.durExempt)
            ok = du >= G.minAlignDur;
            st = st(ok); sp = sp(ok); du = du(ok);
            if isempty(st), continue; end
        end
        if strcmpi(G.instanceMode, 'all')
            sel = true(size(st));
        else
            sel = selectBouts(st, sp, 'Mode', G.instanceMode, ...
                'Gap', G.boutGap, 'GapRef', G.boutGapRef);
        end
        evT = st(sel); evD = du(sel);

        [tr, tVec, kept] = fpAlignedTraces(sig, D.t, evT, G.window, ...
            'Baseline', G.baseline, 'BaseMode', G.baseMode, 'SampleRate', D.sr);
        if isempty(tr), continue; end

        rIdx = tVec >= G.responseWin(1) & tVec <= G.responseWin(2);
        rec(end+1) = struct('condition', sessions.condition{r}, ...
            'mouse', sessions.mouse{r}, 'order', r, 'behavior', G.behaviors{b}, ...
            'traces', tr, 'tVec', tVec, 'evTime', evT(kept), 'evDur', evD(kept), ...
            'evResp', mean(tr(rIdx, :), 1)', ...
            'vals', responseMetrics(mean(tr, 2), tVec, G.responseWin)); %#ok<AGROW>
    end
end
if isempty(rec)
    error('fpGroupCompare:nothing', 'No events found. Check G.behaviors against the scoring.');
end

%% one trace and one value per mouse
grp = struct();
for b = 1:numel(G.behaviors)
    bn = G.behaviors{b};
    bf = matlab.lang.makeValidName(bn);
    for c = 1:numel(G.conditions)
        cf = matlab.lang.makeValidName(G.conditions{c});
        cRec = rec(strcmp({rec.behavior}, bn) & strcmp({rec.condition}, G.conditions{c}));
        g = struct('mouse', {{}}, 'trace', [], 'n', 0, 'tVec', [], ...
            'nEvents', [], 'nRecordings', [], 'vals', cell2struct(cell(numel(metrics), 1), metrics), ...
            'evTraces', [], 'evMouse', {{}}, 'evOrder', [], 'evTime', [], 'evDur', [], 'evResp', []);
        if ~isempty(cRec)
            mice = unique({cRec.mouse});
            tVec = cRec(1).tVec;
            g.tVec = tVec;
            for u = 1:numel(mice)
                sub = cRec(strcmp({cRec.mouse}, mice{u}));
                nEv = sum(arrayfun(@(x) size(x.traces, 2), sub));
                if nEv < G.minEvents, continue; end
                if strcmpi(G.poolMode, 'allEvents')
                    tr = mean([sub.traces], 2);
                    v  = responseMetrics(tr, tVec, G.responseWin);
                else                            % 'recordingMean'
                    tr = mean(cell2mat(arrayfun(@(x) mean(x.traces, 2), sub, 'UniformOutput', false)), 2);
                    v  = struct();
                    for m = 1:numel(metrics)
                        v.(metrics{m}) = mean(arrayfun(@(x) x.vals.(metrics{m}), sub));
                    end
                end
                g.mouse{end+1} = mice{u};
                g.trace(:, end+1) = tr;
                g.nEvents(end+1, 1) = nEv;
                g.nRecordings(end+1, 1) = numel(sub);
                for m = 1:numel(metrics)
                    g.vals.(metrics{m})(numel(g.mouse), 1) = v.(metrics{m});
                end
            end
            g.n = numel(g.mouse);
            % every event, in session order, for heatmaps and matching
            sub = cRec(ismember({cRec.mouse}, g.mouse));
            g.evTraces = [sub.traces];
            g.evMouse  = cell(1, 0);
            for q = 1:numel(sub)
                g.evMouse = [g.evMouse, repmat({sub(q).mouse}, 1, size(sub(q).traces, 2))];
            end
            g.evOrder = cell2mat(arrayfun(@(x) repmat(x.order, numel(x.evTime), 1), sub(:), 'UniformOutput', false));
            g.evTime  = vertcat(sub.evTime);
            g.evDur   = vertcat(sub.evDur);
            g.evResp  = vertcat(sub.evResp);
        end
        grp.(bf).(cf) = g;
    end
end

%% comparisons with the first condition
A = G.conditions{1};
stats = table();
matched = struct();
rng(G.matchSeed);

for b = 1:numel(G.behaviors)
    bn = G.behaviors{b};
    bf = matlab.lang.makeValidName(bn);
    for c = 2:numel(G.conditions)
        B  = G.conditions{c};
        gA = grp.(bf).(matlab.lang.makeValidName(A));
        gB = grp.(bf).(matlab.lang.makeValidName(B));
        if gA.n == 0 || gB.n == 0, continue; end
        pair = matlab.lang.makeValidName([A '_vs_' B]);

        % all events
        [~, ia, ib] = intersect(gA.mouse, gB.mouse);
        paired = numel(ia) >= 2;
        for m = 1:numel(metrics)
            if paired
                s = tTest(gA.vals.(metrics{m})(ia), gB.vals.(metrics{m})(ib), true);
            else
                s = tTest(gA.vals.(metrics{m}), gB.vals.(metrics{m}), false);
            end
            stats = [stats; statsRow(bn, A, B, 'all', metrics{m}, s)]; %#ok<AGROW>
        end

        % the same number of events per mouse in both conditions
        if G.matchInstances
            M = matchEvents(gA, gB, G, metrics);
            if numel(M.mouse) >= 2
                matched.(bf).(pair) = M;
                for m = 1:numel(metrics)
                    s = tTest(M.A.vals.(metrics{m}), M.B.vals.(metrics{m}), true);
                    stats = [stats; statsRow(bn, A, B, 'matched', metrics{m}, s)]; %#ok<AGROW>
                end
            end
        end

        if G.plot
            plotComparison(gA, gB, A, B, bn, 'all events', G);
            if isfield(matched, bf) && isfield(matched.(bf), pair)
                M = matched.(bf).(pair);
                plotComparison(M.A, M.B, A, B, bn, ...
                    sprintf('matched (%s N per mouse)', G.matchPick), G);
            end
        end
    end
end

%% write
R = struct('settings', G, 'sessions', sessions, 'group', grp, ...
    'matched', matched, 'stats', stats);
save(fullfile(outDir, 'group_compare.mat'), 'R', '-v7.3');
writetable(stats, fullfile(outDir, 'stats.csv'));

for b = 1:numel(G.behaviors)
    bn = G.behaviors{b};
    bf = matlab.lang.makeValidName(bn);
    gs = grp.(bf).(matlab.lang.makeValidName(G.conditions{1}));
    for c = 2:numel(G.conditions)
        gs(c) = grp.(bf).(matlab.lang.makeValidName(G.conditions{c}));
    end
    if all([gs.n] == 0), continue; end
    writePerMouse(gs, G.conditions, metrics, fullfile(outDir, [bf '_per_mouse.csv']));
    writeTraces(gs, G.conditions, fullfile(outDir, [bf '_traces.csv']));
    writeHeatmap(gs, G.conditions, G.heatmapBinSec, fullfile(outDir, [bf '_heatmap.csv']));
    if isfield(matched, bf)
        for pr = fieldnames(matched.(bf))'
            M = matched.(bf).(pr{1});
            labels = strsplit(pr{1}, '_vs_');
            writePerMouse([M.A, M.B], labels, metrics, ...
                fullfile(outDir, sprintf('%s_per_mouse_matched_%s.csv', bf, pr{1})));
            writeTraces([M.A, M.B], labels, ...
                fullfile(outDir, sprintf('%s_traces_matched_%s.csv', bf, pr{1})));
        end
    end
end
fprintf('Group comparison written to %s\n', outDir);
end


%% ------------------------------------------------------------------------

function v = responseMetrics(tr, tVec, win)
r  = tVec >= win(1) & tVec <= win(2);
rt = tVec(r);
[pk, at] = max(tr(r));
v = struct('meanResp', mean(tr(r)), 'peak', pk, 'auc', trapz(rt, tr(r)), ...
    'peakLatency', rt(at));
end


function M = matchEvents(gA, gB, G, metrics)
shared = intersect(unique(gA.evMouse), unique(gB.evMouse));
M.mouse = {};
M.A = struct('mouse', {{}}, 'trace', [], 'n', 0, 'tVec', gA.tVec);
M.B = M.A;
M.A.evTraces = []; M.A.evMouse = {}; M.A.evResp = [];
M.B.evTraces = []; M.B.evMouse = {}; M.B.evResp = [];
for u = 1:numel(shared)
    iA = orderedEvents(gA, shared{u});
    iB = orderedEvents(gB, shared{u});
    N = min(numel(iA), numel(iB));
    if N < G.matchMinN, continue; end
    iA = iA(pickN(numel(iA), N, G.matchPick));
    iB = iB(pickN(numel(iB), N, G.matchPick));
    M.mouse{end+1} = shared{u};
    for side = 'AB'
        if side == 'A', g = gA; ii = iA; else, g = gB; ii = iB; end
        h = M.(side);
        tr = mean(g.evTraces(:, ii), 2);
        v = responseMetrics(tr, g.tVec, G.responseWin);
        h.mouse{end+1} = shared{u};
        h.trace(:, end+1) = tr;
        h.nEvents(numel(h.mouse), 1) = N;
        for m = 1:numel(metrics)
            h.vals.(metrics{m})(numel(h.mouse), 1) = v.(metrics{m});
        end
        h.evTraces = [h.evTraces, g.evTraces(:, ii)];
        h.evMouse  = [h.evMouse, g.evMouse(ii)];
        h.evResp   = [h.evResp; g.evResp(ii)];
        h.n = numel(h.mouse);
        M.(side) = h;
    end
end
end


function ii = orderedEvents(g, mouse)
% a mouse's events in recording order, then by time within the recording
ii = find(strcmp(g.evMouse, mouse));
[~, o] = sortrows([g.evOrder(ii), g.evTime(ii)]);
ii = ii(o);
end


function sel = pickN(nAvail, N, mode)
switch lower(mode)
    case 'first',  sel = 1:N;
    case 'spread', sel = unique(round(linspace(1, nAvail, N)));
    case 'random', sel = sort(randperm(nAvail, N));
    otherwise,     error('Unknown matchPick: %s', mode);
end
end


function s = tTest(x, y, paired)
% two-tailed t test without the Statistics Toolbox; Welch's when unpaired
x = x(:); y = y(:);
if paired
    ok = ~isnan(x) & ~isnan(y);
    d = y(ok) - x(ok);
    n = numel(d);
    df = n - 1;
    t = mean(d) / (std(d) / sqrt(n));
    s.test = 'paired t';
    s.n = n;
else
    x = x(~isnan(x)); y = y(~isnan(y));
    vx = var(x) / numel(x); vy = var(y) / numel(y);
    t  = (mean(y) - mean(x)) / sqrt(vx + vy);
    df = (vx + vy)^2 / (vx^2 / (numel(x) - 1) + vy^2 / (numel(y) - 1));
    s.test = 'Welch t';
    s.n = numel(x) + numel(y);
end
s.meanA = mean(x); s.meanB = mean(y);
s.t = t; s.df = df;
if isfinite(t) && isfinite(df) && df > 0
    s.p = betainc(df / (df + t^2), df / 2, 0.5);
else
    s.p = NaN;                                % too few values to test
end
end


function row = statsRow(behavior, A, B, events, metric, s)
row = table(string(behavior), string(A), string(B), string(events), string(metric), ...
    string(s.test), s.n, s.meanA, s.meanB, s.t, s.df, s.p, 'VariableNames', ...
    {'behavior', 'condition_A', 'condition_B', 'events', 'metric', 'test', 'n', ...
     'mean_A', 'mean_B', 't', 'df', 'p'});
end


function writePerMouse(gs, conds, metrics, file)
rows = {};
for c = 1:numel(gs)
    g = gs(c);
    for u = 1:g.n
        v = cellfun(@(m) g.vals.(m)(u), metrics, 'UniformOutput', false);
        rows(end+1, :) = [{conds{c}, g.mouse{u}, g.nEvents(u)}, v]; %#ok<AGROW>
    end
end
writetable(cell2table(rows, 'VariableNames', [{'condition', 'mouse', 'n_events'}, metrics]), file);
end


function writeTraces(gs, conds, file)
k = find([gs.n] > 0, 1);
tv = gs(k).tVec(:);
cols = {tv}; names = {'time_s'};
for c = 1:numel(gs)
    g = gs(c);
    if g.n == 0, continue; end
    cn = matlab.lang.makeValidName(conds{c});
    cols{end+1} = mean(g.trace, 2);                    names{end+1} = [cn '_mean']; %#ok<AGROW>
    cols{end+1} = std(g.trace, 0, 2) ./ sqrt(g.n);     names{end+1} = [cn '_sem'];  %#ok<AGROW>
    for u = 1:g.n
        cols{end+1} = g.trace(:, u); %#ok<AGROW>
        names{end+1} = matlab.lang.makeValidName([cn '_' g.mouse{u}]); %#ok<AGROW>
    end
end
writetable(array2table(cell2mat(cols), 'VariableNames', names), file);
end


function writeHeatmap(gs, conds, binSec, file)
% one row per event, sorted by response within each condition, time binned
k = find([gs.n] > 0, 1);
tv = gs(k).tVec(:);
w  = max(1, round(binSec / median(diff(tv))));
nb = floor(numel(tv) / w);
tb = arrayfun(@(i) mean(tv((i-1)*w+1 : i*w)), 1:nb);
rows = []; cond = {}; mouse = {};
for c = 1:numel(gs)
    g = gs(c);
    if g.n == 0, continue; end
    [~, o] = sort(g.evResp, 'descend');
    for e = o(:)'
        x = g.evTraces(:, e);
        rows(end+1, :) = arrayfun(@(i) mean(x((i-1)*w+1 : i*w)), 1:nb); %#ok<AGROW>
        cond{end+1, 1} = conds{c};      %#ok<AGROW>
        mouse{end+1, 1} = g.evMouse{e}; %#ok<AGROW>
    end
end
names = matlab.lang.makeValidName(arrayfun(@(x) sprintf('t_%+.3f', x), tb, 'UniformOutput', false));
T = [table(cond, mouse, 'VariableNames', {'condition', 'mouse'}), ...
     array2table(rows, 'VariableNames', names)];
writetable(T, file);
end


function plotComparison(gA, gB, A, B, behavior, label, G)
colA = [0.35 0.35 0.35]; colB = [0.85 0.33 0.10];
figure('Color', 'w', 'Position', [60 60 1300 400]);

subplot(1, 3, 1); hold on;
h = gobjects(2, 1);
for side = 1:2
    if side == 1, g = gA; cc = colA; else, g = gB; cc = colB; end
    mu = mean(g.trace, 2)'; se = (std(g.trace, 0, 2) ./ sqrt(g.n))';
    tv = g.tVec(:)';
    fill([tv, fliplr(tv)], [mu + se, fliplr(mu - se)], cc + (1 - cc) * 0.8, 'EdgeColor', 'none');
    h(side) = plot(tv, mu, 'Color', cc, 'LineWidth', 1.5);
end
xline(0, '--k');
xlim(G.window);
xlabel('time from onset (s)'); ylabel(G.signal);
legend(h, {sprintf('%s (n=%d)', A, gA.n), sprintf('%s (n=%d)', B, gB.n)}, ...
    'Box', 'off', 'Location', 'northwest');
title(sprintf('%s, %s', strrep(behavior, '_', ' '), label));
box off;

subplot(1, 3, 2); hold on;
[~, ia, ib] = intersect(gA.mouse, gB.mouse);
for u = 1:numel(ia)
    plot([1 2], [gA.vals.meanResp(ia(u)), gB.vals.meanResp(ib(u))], '-o', ...
        'Color', [0.6 0.6 0.6], 'MarkerFaceColor', 'w');
end
plot([0.8 1.2], mean(gA.vals.meanResp) * [1 1], 'Color', colA, 'LineWidth', 2);
plot([1.8 2.2], mean(gB.vals.meanResp) * [1 1], 'Color', colB, 'LineWidth', 2);
set(gca, 'XTick', [1 2], 'XTickLabel', {A, B}); xlim([0.5 2.5]);
ylabel(sprintf('mean %g-%g s', G.responseWin));
box off;

subplot(1, 3, 3);
[~, oA] = sort(gA.evResp, 'descend'); [~, oB] = sort(gB.evResp, 'descend');
imagesc(gA.tVec, 1:(numel(oA) + numel(oB)), [gA.evTraces(:, oA), gB.evTraces(:, oB)]');
hold on; xline(0, '--w'); yline(numel(oA) + 0.5, 'w', 'LineWidth', 2);
colormap(gca, parula); cb = colorbar; cb.Label.String = G.signal;
xlabel('time from onset (s)'); ylabel(sprintf('event (%s above, %s below)', A, B));
end
