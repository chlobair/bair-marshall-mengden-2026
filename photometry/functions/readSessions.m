function T = readSessions(file)
%READSESSIONS  The sessions CSV as a table, with paths made absolute.
T = readtable(file, 'TextType', 'char', 'Delimiter', ',');
need = {'session', 'mouse', 'condition', 'included', 'raw', 'annotations'};
missing = need(~ismember(need, T.Properties.VariableNames));
if ~isempty(missing)
    error('readSessions:columns', '%s is missing column(s): %s', file, strjoin(missing, ', '));
end
for c = {'session', 'mouse', 'condition', 'raw', 'annotations'}
    T.(c{1}) = cellstr(string(T.(c{1})));
end
if ~islogical(T.included)
    T.included = ismember(lower(strtrim(string(T.included))), ["true", "1", "yes"]);
end
root = fileparts(file);
for c = {'raw', 'annotations'}
    for r = 1:height(T)
        p = T.(c{1}){r};
        if ~startsWith(p, {'/', '\'}) && ~contains(p, ':')
            T.(c{1}){r} = fullfile(root, p);
        end
    end
end
end
