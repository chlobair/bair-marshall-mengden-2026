%% run_photometry.m
% Fiber photometry with behavior scored from video.
%   1. fpProcessSession  each recording: sync to video, dF/F, z-score
%   2. fpGroupCompare    event-aligned responses, compared between conditions
%   3. fpBlockDynamics   response on one presentation vs latency on the next
%
% Recordings are listed in a sessions CSV (see sessions_example.csv):
%   session      a unique name; output is <session>_processed.mat
%   mouse        animal ID; responses are averaged per mouse
%   condition    e.g. pre / post; compared in the order given in G.conditions
%   included     true / false
%   raw          TDT block folder (or .mat, see functions/fpLoadRaw.m)
%   annotations  behavior annotator CSV for the session video
% Relative paths are taken from the folder holding the sessions CSV.

clearvars; close all;
here = fileparts(mfilename('fullpath'));
addpath(here, fullfile(here, 'functions'));

sessionsFile = fullfile(here, 'sessions_example.csv');
outDir       = fullfile(here, 'output');

steps = {'process', 'compare', 'blocks'};     % which steps to run

%% ---- 1. processing ------------------------------------------------------
S.streams = struct('signal', 'Dv1S', 'isosbestic', 'Dv2S', 'trigger', 'Trig');  % TDT store names
S.sr      = [];               % Hz; [] = from the recording

% sync: the frame the LED comes on is scored in the video as S.syncBehavior
S.syncBehavior = 'blue_light_on';
S.ledMethod    = 'localFrac'; % 'localFrac' | 'thresh' | 'manual'
S.ledFrac      = 0.5;
S.ledThresh    = [];
S.ledManual    = [];
S.tailThresh   = 100;         % signal level that marks the end of the recording
S.trimStart    = 60;          % s after LED onset discarded (initial bleaching)

% behavior annotations
S.annotationScale  = 1;       % corrects a video whose frame rate is mislabelled
S.annotationOffset = 0;       % s added to every annotation time
S.mergeBouts       = false;   % merge overlapping bouts of the same behavior
S.mergeGap         = 0;
S.mergeBehaviors   = {};      % {} = all
S.minBoutDur       = 0;       % s; drop shorter bouts
S.minDurBehaviors  = {};      % {} = all (list them to protect point events)
S.combine          = {'pup_interaction', {'pup_sniff', 'pup_contact'}};  % {new, members}
S.combineGap       = 3;

% TTL pulses on the trigger input (e.g. a stimulus played by the rig)
S.ttlName       = 'TTL';      % added to the behaviors under this name
S.ttlThresh     = 2.5;        % [] = do not look for pulses
S.ttlRefractory = 0.05;       % s

% dF/F
S.smoothSec     = 0.49;       % moving-average window
S.dffMethod     = 'isosbestic';   % 'isosbestic' | 'baselineFit' | 'auto'
S.dffPolyOrder  = 2;          % for 'baselineFit'
S.maskDropout   = true;
S.dropoutFrac   = 0.5;
S.dropoutMargin = 0.25;

% z-score: mean and SD of dF/F over a baseline period
S.zMethod = 'window';         % 'window' | 'wholeTrace' | 'fixedWindow'
S.zAnchor = 'subject_in';     % 'window': relative to the first bout of this
S.zWindow = [-120 0];         % s; video seconds for 'fixedWindow'

S.plot          = false;
S.plotBehaviors = {};
S.verbose       = false;

%% ---- 2. comparison between conditions -----------------------------------
G.conditions  = {'pre', 'post'};   % the first is the reference
G.behaviors   = {'pup_sniff', 'virgin_interaction'};
G.signal      = 'z';               % 'z' | 'dff'

G.minAlignDur  = 0.5;              % s; shorter bouts are not used as events
G.durExempt    = {'TTL'};          % point events the minimum does not apply to
G.instanceMode = 'all';            % 'all' | 'first' | 'last' bout of each cluster
G.boutGap      = 2;                % s between clusters (or TTL trains)
G.boutGapRef   = 'stop';

G.window      = [-5 15];           % s around onset
G.baseline    = [-5 0];            % s; each event's own baseline, [] for none
G.baseMode    = 'subtract';        % 'subtract' | 'zscore'
G.responseWin = [0 5];             % s; metrics are computed over this

G.poolMode  = 'recordingMean';     % 'recordingMean' | 'allEvents'
G.minEvents = 1;                   % per mouse

G.matchInstances = true;           % also compare with N events per mouse in both
G.matchPick      = 'spread';       % 'spread' | 'first' | 'random'
G.matchMinN      = 2;
G.matchSeed      = 1;

G.heatmapBinSec = 0.25;
G.plot          = true;

%% ---- 3. presentation-to-presentation dynamics ----------------------------
K.conditions       = G.conditions;
K.signal           = 'z';
K.blockOpen        = 'subject_in';      % stimulus placed in the cage
K.blockClose       = 'subject_out';     % stimulus removed
K.minBlockDur      = 3;
K.skipBlocksWith   = {'virgin_interaction'};   % blocks with a different stimulus
K.latencyBehavior  = 'pup_contact';
K.minLatency       = 2;                 % s; faster means the stimulus landed on the animal
K.censorMode       = 'fixed';           % no approach: 'fixed' | 'blockDuration' | 'drop'
K.censorValue      = 120;               % s, for 'fixed'
K.minOpportunity   = 30;                % s; shorter blocks without approach are dropped
K.responseBehavior = 'pup_sniff';
K.minAlignDur      = 0.5;
K.traceWin         = [-10 20];
K.responseWin      = [0 5];
K.preWin           = [-5 -1];
K.minBoutPeak      = 1;                 % z; bouts with no response are left out
K.minBlockResponse = 1;
K.metric           = 'deltaZ';          % 'deltaZ' | 'peak' | 'meanResp'
K.summary          = 'mean';            % over a block's bouts: 'mean' | 'first' | 'max'
K.plot             = true;

%% ---- run ----------------------------------------------------------------
sessions = readSessions(sessionsFile);
procDir  = fullfile(outDir, 'sessions');
if ~isfolder(procDir), mkdir(procDir); end

if ismember('process', steps)
    for r = 1:height(sessions)
        data = fpProcessSession(sessions.raw{r}, sessions.annotations{r}, S);
        save(fullfile(procDir, [sessions.session{r} '_processed.mat']), 'data', '-v7.3');
    end
end
if ismember('compare', steps)
    fpGroupCompare(sessions, procDir, G, fullfile(outDir, 'compare'));
end
if ismember('blocks', steps)
    fpBlockDynamics(sessions, procDir, K, fullfile(outDir, 'blocks'));
end
