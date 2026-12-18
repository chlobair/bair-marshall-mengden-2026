function fig = fpPlotSession(data, behaviors)
%FPPLOTSESSION  Whole-session z-score with the scored behavior underneath.
%
%   fig = fpPlotSession(data, behaviors)
%
%   behaviors  cell list of behavior fields to draw; {} = all

if nargin < 2 || isempty(behaviors)
    behaviors = fieldnames(data.beh);
end
behaviors = behaviors(isfield(data.beh, behaviors));
nB = numel(behaviors);
cols = lines(max(nB, 1));

fig = figure('Color', 'w', 'Position', [60 60 1400 520]);

ax1 = subplot(4, 1, 1:2); hold(ax1, 'on');
plot(ax1, data.t, data.z, 'k', 'LineWidth', 0.5);
yl = ylim(ax1);
patch(ax1, data.zWindow([1 2 2 1]), yl([1 1 2 2]), [0.6 0.6 0.6], ...
    'EdgeColor', 'none', 'FaceAlpha', 0.15);
ylim(ax1, yl);
ylabel(ax1, 'z-score');
[~, name] = fileparts(data.rawFile);
title(ax1, name, 'Interpreter', 'none');
box(ax1, 'off');

ax2 = subplot(4, 1, 3:4); hold(ax2, 'on');
for b = 1:nB
    x = data.beh.(behaviors{b});
    for k = 1:x.n
        stop = max(x.stop(k), x.start(k) + 0.5);     % point events stay visible
        patch(ax2, [x.start(k) stop stop x.start(k)], b + [-0.4 -0.4 0.4 0.4], ...
            cols(b, :), 'EdgeColor', 'none');
    end
end
set(ax2, 'YTick', 1:nB, 'YTickLabel', strrep(behaviors, '_', ' '), 'YDir', 'reverse');
ylim(ax2, [0.4 nB + 0.6]);
xlabel(ax2, 'video time (s)');
box(ax2, 'off');
linkaxes([ax1 ax2], 'x');
xlim(ax1, [data.t(1) data.t(end)]);
end
