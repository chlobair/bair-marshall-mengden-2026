function [sig, iso, trig, sr] = fpLoadRaw(rawPath, streams)
%FPLOADRAW  Signal, isosbestic and trigger channels of one recording.
%
%   [sig, iso, trig, sr] = fpLoadRaw(rawPath, streams)
%
%   rawPath  a TDT block folder, read with TDTbin2mat from the TDT MATLAB
%            SDK, or a .mat file holding vectors sig, iso, trig and the
%            sampling rate sr
%   streams  TDT store names: .signal, .isosbestic, .trigger

if isfolder(rawPath)
    if exist('TDTbin2mat', 'file') ~= 2
        error('fpLoadRaw:noSDK', ['TDTbin2mat not found. Install the TDT MATLAB ' ...
            'SDK and add it to the path.']);
    end
    d = TDTbin2mat(rawPath, 'TYPE', {'streams'});
    s = d.streams;
    need = {streams.signal, streams.isosbestic, streams.trigger};
    missing = need(~isfield(s, need));
    if ~isempty(missing)
        error('fpLoadRaw:noStream', 'Stream(s) %s not in %s. Available: %s', ...
            strjoin(missing, ', '), rawPath, strjoin(fieldnames(s), ', '));
    end
    sig  = double(s.(streams.signal).data(:));
    iso  = double(s.(streams.isosbestic).data(:));
    trig = double(s.(streams.trigger).data(:));
    sr   = double(s.(streams.signal).fs);
else
    m = load(rawPath);
    for f = {'sig', 'iso', 'trig', 'sr'}
        if ~isfield(m, f{1})
            error('fpLoadRaw:badMat', '%s has no variable "%s".', rawPath, f{1});
        end
    end
    sig  = double(m.sig(:));
    iso  = double(m.iso(:));
    trig = double(m.trig(:));
    sr   = double(m.sr);
end

% the three stores are sampled together; trim any trailing mismatch
n = min([numel(sig), numel(iso), numel(trig)]);
sig = sig(1:n); iso = iso(1:n); trig = trig(1:n);
end
