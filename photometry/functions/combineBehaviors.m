function beh = combineBehaviors(beh, newName, members, gap)
%COMBINEBEHAVIORS  New behavior from the interval union of several others.
%
%   beh = combineBehaviors(beh, newName, members, gap)
%
%   e.g. combineBehaviors(beh, 'pup_interaction', {'pup_sniff', 'pup_contact'}, 3)
%   Member bouts that overlap, or are separated by less than gap seconds,
%   become one bout. Members that were not scored are skipped.

if nargin < 4, gap = 0; end
members = cellstr(members);
members = members(isfield(beh, members));
if isempty(members), return; end

s = []; e = [];
for m = 1:numel(members)
    s = [s; beh.(members{m}).start(:)]; %#ok<AGROW>
    e = [e; beh.(members{m}).stop(:)];  %#ok<AGROW>
end
if isempty(s), return; end

[s, ord] = sort(s);
e = e(ord);
cs = s(1); ce = e(1);
for i = 2:numel(s)
    if s(i) <= ce(end) + gap
        ce(end) = max(ce(end), e(i));
    else
        cs(end+1, 1) = s(i); %#ok<AGROW>
        ce(end+1, 1) = e(i); %#ok<AGROW>
    end
end

f = matlab.lang.makeValidName(newName);
beh.(f) = struct('start', cs, 'stop', ce, 'dur', ce - cs, 'n', numel(cs), ...
    'name', newName, 'members', {members});
end
