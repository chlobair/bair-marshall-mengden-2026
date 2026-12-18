function [beh, T] = loadAnnotatorCSV(csvPath, varargin)
%LOADANNOTATORCSV  Read a behavior annotator CSV into a struct of bouts.
%
%   [beh, T] = loadAnnotatorCSV(csvPath, 'Name', value, ...)
%
%   Reads the output of the behavior annotator (columns behavior,
%   start_time_s, stop_time_s, and optionally duration_s, start_frame,
%   stop_frame, key). Times are video seconds.
%
%   beh.<behavior> has fields start, stop, dur (n x 1, s), n, name and,
%   when bouts are not merged, startFrame and stopFrame.
%   T is the table of all bouts, sorted by start time.
%
% OPTIONS
%   'Scale'        multiply every time by this before 'Offset', for a video
%                  whose declared frame rate differs from the capture rate.
%                  Default 1.
%   'Offset'       seconds added to every time. Default 0.
%   'MinDur'       drop bouts shorter than this (s). Default 0.
%   'MinDurWhich'  behaviors 'MinDur' applies to; {} = all
%   'Merge'        merge overlapping bouts of the same behavior. Default false.
%   'MergeGap'     also join bouts closer than this (s). Default 0.
%   'MergeWhich'   behaviors 'Merge' applies to; {} = all
%   'Verbose'      print a summary. Default true.

p = inputParser;
p.addParameter('Scale',       1,     @(x) isnumeric(x) && isscalar(x) && x > 0);
p.addParameter('Offset',      0,     @(x) isnumeric(x) && isscalar(x));
p.addParameter('MinDur',      0,     @(x) isnumeric(x) && isscalar(x));
p.addParameter('MinDurWhich', {},    @(x) iscell(x) || ischar(x) || isstring(x));
p.addParameter('Merge',       false, @(x) islogical(x) || isnumeric(x));
p.addParameter('MergeGap',    0,     @(x) isnumeric(x) && isscalar(x));
p.addParameter('MergeWhich',  {},    @(x) iscell(x) || ischar(x) || isstring(x));
p.addParameter('Verbose',     true,  @(x) islogical(x) || isnumeric(x));
p.parse(varargin{:});
opt = p.Results;
opt.MergeWhich  = cellstr(opt.MergeWhich);
opt.MinDurWhich = cellstr(opt.MinDurWhich);

if ~isfile(csvPath)
    error('loadAnnotatorCSV:fileNotFound', 'Annotation file not found:\n  %s', csvPath);
end

io = detectImportOptions(csvPath, 'Delimiter', ',');
io = setvartype(io, io.VariableNames, 'char');
T  = readtable(csvPath, io);

need = {'behavior', 'start_time_s', 'stop_time_s'};
if ~all(ismember(need, T.Properties.VariableNames))
    error('loadAnnotatorCSV:badColumns', '%s needs columns %s.', csvPath, strjoin(need, ', '));
end
for c = {'start_time_s', 'stop_time_s', 'duration_s', 'start_frame', 'stop_frame'}
    if ismember(c{1}, T.Properties.VariableNames)
        T.(c{1}) = str2double(strtrim(string(T.(c{1}))));
    end
end
T.behavior = strtrim(string(T.behavior));
T = T(~isnan(T.start_time_s) & strlength(T.behavior) > 0, :);

T.start_time_s = T.start_time_s * opt.Scale + opt.Offset;
T.stop_time_s  = T.stop_time_s  * opt.Scale + opt.Offset;
T.duration_s   = T.stop_time_s - T.start_time_s;

if opt.MinDur > 0
    T = T(~inList(T.behavior, opt.MinDurWhich) | T.duration_s >= opt.MinDur, :);
end

T = sortrows(T, 'start_time_s');
T.behaviorField = string(matlab.lang.makeValidName(cellstr(T.behavior)));

[uField, ia] = unique(T.behaviorField, 'stable');
uRaw = T.behavior(ia);

beh = struct();
for b = 1:numel(uField)
    m  = T.behaviorField == uField(b);
    st = T.start_time_s(m);
    sp = T.stop_time_s(m);
    doMerge = opt.Merge && inList(uRaw(b), opt.MergeWhich);
    if doMerge
        [st, sp] = mergeIntervals(st, sp, opt.MergeGap);
    end
    f = char(uField(b));
    beh.(f).start = st(:);
    beh.(f).stop  = sp(:);
    beh.(f).dur   = sp(:) - st(:);
    beh.(f).n     = numel(st);
    beh.(f).name  = char(uRaw(b));
    if ismember('start_frame', T.Properties.VariableNames) && ~doMerge
        beh.(f).startFrame = T.start_frame(m);
        beh.(f).stopFrame  = T.stop_frame(m);
    end
end

if opt.Verbose
    fprintf('  %s: %d bouts of %d behaviors\n', csvPath, height(T), numel(uField));
end
end


function tf = inList(names, list)
names = cellstr(names);
if isempty(list), tf = true(numel(names), 1); return; end
tf = ismember(names(:), list) | ismember(matlab.lang.makeValidName(names(:)), list);
end


function [s, e] = mergeIntervals(s, e, gap)
[s, ord] = sort(s(:));
e = e(ord);
ks = s(1); ke = e(1);
for i = 2:numel(s)
    if s(i) <= ke(end) + gap
        ke(end) = max(ke(end), e(i));
    else
        ks(end+1, 1) = s(i); %#ok<AGROW>
        ke(end+1, 1) = e(i); %#ok<AGROW>
    end
end
s = ks; e = ke;
end
