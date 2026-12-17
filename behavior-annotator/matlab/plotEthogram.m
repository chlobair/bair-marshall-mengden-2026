function summary = plotEthogram(csvPath, savePath)
% PLOTETHOGRAM  Plot a behavior ethogram from a manual_vid_annotator CSV.
%
%   plotEthogram()                   - prompts for a CSV file
%   plotEthogram(csvPath)            - plot from the given CSV
%   plotEthogram(csvPath, savePath)  - also save the figure (ext sets format:
%                                      .png .pdf .svg .fig)
%   summary = plotEthogram(...)      - also return per-behavior stats as a table
%
%   Draws one row of bout bars per behavior over the session, a bar of total
%   time per behavior below it, and prints a summary table. Behaviors are read
%   from the CSV and sorted by name, so colors are the same across sessions
%   that share an ethogram.
%
%   Required columns: behavior, start_time_s, stop_time_s.

%% ---- input ----
if nargin < 1 || isempty(csvPath)
    [f, p] = uigetfile({'*.csv','Annotation CSV'}, 'Select annotation CSV');
    if isequal(f, 0); return; end
    csvPath = fullfile(p, f);
end
if nargin < 2, savePath = ''; end

%% ---- read + validate ----
T = readtable(csvPath, 'TextType', 'string');
vn = string(T.Properties.VariableNames);
req = ["behavior", "start_time_s", "stop_time_s"];
missing = req(~ismember(req, vn));
if ~isempty(missing)
    error('CSV missing required column(s): %s', strjoin(missing, ', '));
end
if height(T) == 0
    warning('No events found in %s', csvPath);
    summary = table();
    return;
end

% session label for the title (fall back to filename)
if ismember("session_id", vn)
    sessionID = T.session_id(1);
else
    [~, nm] = fileparts(csvPath);
    sessionID = string(nm);
end

%% ---- behaviors + stable colors ----
behaviors = sort(unique(T.behavior));
nBeh = numel(behaviors);

palette = [ ...
    0.20 0.45 0.70;   % blue
    0.85 0.37 0.01;   % orange
    0.47 0.67 0.19;   % green
    0.64 0.08 0.18;   % red
    0.49 0.18 0.56;   % purple
    0.30 0.75 0.93;   % cyan
    0.93 0.69 0.13;   % gold
    0.40 0.40 0.40];  % gray
if nBeh > size(palette, 1)
    palette = [palette; lines(nBeh - size(palette, 1))];
end
colors = palette(1:nBeh, :);

%% ---- per-behavior summary stats ----
beh        = strings(nBeh, 1);
n_bouts    = zeros(nBeh, 1);
total_s    = zeros(nBeh, 1);
mean_bout_s   = zeros(nBeh, 1);
median_bout_s = zeros(nBeh, 1);
for i = 1:nBeh
    rows = T.behavior == behaviors(i);
    d = T.stop_time_s(rows) - T.start_time_s(rows);
    beh(i)           = behaviors(i);
    n_bouts(i)       = numel(d);
    total_s(i)       = sum(d);
    mean_bout_s(i)   = mean(d);
    median_bout_s(i) = median(d);
end
% The CSV does not store video length, so percentages are of the time from 0
% to the end of the last bout.
observedSpan = max(T.stop_time_s);
pct_observed = 100 * total_s / observedSpan;

summary = table(beh, n_bouts, total_s, mean_bout_s, median_bout_s, pct_observed, ...
    'VariableNames', {'behavior','n_bouts','total_s','mean_bout_s', ...
                      'median_bout_s','pct_observed'});
fprintf('\nEthogram summary: %s\n', sessionID);
fprintf('  (pct_observed = %% of time from 0 to last event @ %.1f s)\n', observedSpan);
disp(summary);

%% ---- figure: raster (top) + total-time bar (bottom) ----
fig = figure('Color', 'w', 'Position', [100 100 1000 560]);
tl = tiledlayout(fig, 4, 1, 'TileSpacing', 'compact', 'Padding', 'compact');

% --- raster ---
ax1 = nexttile(tl, 1, [3 1]);
hold(ax1, 'on');
barH = 0.7;
for i = 1:nBeh
    rows = T.behavior == behaviors(i);
    s = T.start_time_s(rows);
    e = T.stop_time_s(rows);
    K = numel(s);
    if K == 0, continue; end
    X = [s, e, e, s]';                              % 4 x K
    yTop = i + barH/2;  yBot = i - barH/2;
    Y = repmat([yBot; yBot; yTop; yTop], 1, K);     % 4 x K
    patch(ax1, 'XData', X, 'YData', Y, ...
          'FaceColor', colors(i, :), 'EdgeColor', 'none', 'FaceAlpha', 0.92);
end
hold(ax1, 'off');
xlim(ax1, [0, observedSpan * 1.02]);
ylim(ax1, [0.5, nBeh + 0.5]);
set(ax1, 'YTick', 1:nBeh, 'YTickLabel', behaviors, ...
    'TickLabelInterpreter', 'none', 'YDir', 'reverse', ...
    'Box', 'on', 'Layer', 'top');
ax1.XGrid = 'on';  ax1.YGrid = 'off';  ax1.GridAlpha = 0.15;
ylabel(ax1, 'behavior');
title(ax1, sessionID, 'Interpreter', 'none');
set(ax1, 'XTickLabel', []);

% --- total-time bar ---
ax2 = nexttile(tl, 4, [1 1]);
b = barh(ax2, 1:nBeh, total_s, 'FaceColor', 'flat', 'EdgeColor', 'none');
b.CData = colors;
set(ax2, 'YTick', 1:nBeh, 'YTickLabel', behaviors, ...
    'TickLabelInterpreter', 'none', 'YDir', 'reverse', 'Box', 'on');
xlabel(ax2, 'total time (s)');
ax2.XGrid = 'on';  ax2.GridAlpha = 0.15;

%% ---- optional save ----
if ~isempty(savePath)
    [~, ~, ext] = fileparts(savePath);
    switch lower(ext)
        case '.fig'
            savefig(fig, savePath);
        case {'.png', '.pdf', '.svg'}
            exportgraphics(fig, savePath, 'Resolution', 300);
        otherwise
            exportgraphics(fig, [savePath '.png'], 'Resolution', 300);
    end
    fprintf('Saved figure: %s\n', savePath);
end

if nargout == 0, clear summary; end
end
