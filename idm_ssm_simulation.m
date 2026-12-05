%% IDM car-following + surrogate safety measures (SSM) generator
% Part 1 of: Domain-constrained, explainable crash risk framework
%
% Simulates a platoon on a single highway lane under varying rain,
% traffic density and leader volatility. Each scenario yields one row of
% features (min TTC, TET, hard-braking count, speed variance, ...) that
% is exported to CSV for the Python risk model (Part 2).
%
% Requires MATLAB R2016b+ (local functions in scripts). No toolboxes.

clear; clc; close all;
rng(42);                                   % reproducibility

%% Global settings
cfg.dt        = 0.1;      % time step [s]
cfg.Tsim      = 300;      % simulated duration [s]
cfg.N         = 15;       % vehicles in platoon (1 = leader)
cfg.L         = 4.5;      % vehicle length [m]
cfg.ttcThresh = 3.0;      % TTC threshold for conflict [s]
cfg.hardBrake = -3.0;     % hard-braking threshold [m/s^2]
cfg.nScen     = 400;      % number of scenarios

%% Scenario sweep (random sampling of conditions)
rain     = rand(cfg.nScen,1);              % 0 = dry, 1 = heavy rain
gap0     = 15 + 45*rand(cfg.nScen,1);      % initial gap [m] (proxy for density)
leadVol  = 0.2 + 2.3*rand(cfg.nScen,1);    % leader speed volatility [m/s]
vFree    = 25 + 5*rand(cfg.nScen,1);       % free-flow speed [m/s] (90-108 km/h)

results = zeros(cfg.nScen, 11);
for k = 1:cfg.nScen
    out = simulateScenario(cfg, rain(k), gap0(k), leadVol(k), vFree(k));
    results(k,:) = [k, rain(k), gap0(k), leadVol(k), vFree(k), ...
                    out.minTTC, out.TET, out.nHardBrake, ...
                    out.speedStd, out.meanSpeed, out.crash];
end

T = array2table(results, 'VariableNames', ...
    {'scenario','rain','gap0','leadVol','vFree', ...
     'minTTC','TET','nHardBrake','speedStd','meanSpeed','crash'});
writetable(T, 'idm_ssm_features.csv');
fprintf('Saved %d scenarios to idm_ssm_features.csv\n', cfg.nScen);
fprintf('Crash rate: %.1f%%\n', 100*mean(T.crash));

%% Diagnostic plots
figure('Name','SSM vs conditions','Position',[100 100 1000 380]);
subplot(1,3,1);
scatter(T.rain, T.minTTC, 14, T.leadVol, 'filled'); colorbar;
xlabel('Rain intensity'); ylabel('Min TTC [s]'); title('Min TTC vs rain');
ylim([0 20]); grid on;
subplot(1,3,2);
scatter(T.leadVol, T.TET, 14, T.rain, 'filled'); colorbar;
xlabel('Leader volatility [m/s]'); ylabel('TET [s]'); title('Exposure vs volatility');
grid on;
subplot(1,3,3);
scatter(T.gap0, T.nHardBrake, 14, T.rain, 'filled'); colorbar;
xlabel('Initial gap [m]'); ylabel('Hard-braking events'); title('Hard braking vs gap');
grid on;

% Example trajectory for one high-risk scenario
[~, idx] = min(T.minTTC);
ex = simulateScenario(cfg, T.rain(idx), T.gap0(idx), T.leadVol(idx), T.vFree(idx));
figure('Name','Example scenario','Position',[100 100 900 600]);
t = (0:size(ex.v,2)-1)*cfg.dt;
subplot(2,1,1); plot(t, ex.v'); grid on;
xlabel('Time [s]'); ylabel('Speed [m/s]');
title(sprintf('Highest-risk scenario (rain=%.2f, minTTC=%.2f s)', T.rain(idx), T.minTTC(idx)));
subplot(2,1,2); plot(t, ex.ttc(2:end,:)'); grid on; ylim([0 15]);
xlabel('Time [s]'); ylabel('TTC [s]'); yline(cfg.ttcThresh,'r--','Threshold');

%% ===================== Local functions =====================

function out = simulateScenario(cfg, rain, gap0, leadVol, vFree)
    N = cfg.N; dt = cfg.dt; nSteps = round(cfg.Tsim/dt);

    % --- Weather effects (domain knowledge) ---
    v0   = vFree*(1 - 0.15*rain);            % desired speed drops in rain
    mu   = 0.8*(1 - 0.5*rain);               % tyre-road friction
    bMax = mu*9.81;                           % physical braking limit [m/s^2]

    % --- Driver heterogeneity (per vehicle) ---
    T0    = 1.5*(1 + 0.3*rain);               % base desired headway [s]
    Thw   = T0 .* exp(0.25*randn(N,1));       % lognormal headway spread
    Thw   = max(Thw, 0.6);                    % aggressive-driver floor
    aMax  = 1.0 + 0.5*rand(N,1);              % max acceleration [m/s^2]
    bComf = 1.5 + 0.5*rand(N,1);              % comfortable decel [m/s^2]
    s0    = 2.0;                              % minimum gap [m]
    sigPerc = 0.03;                           % relative gap perception noise

    % --- State ---
    x = zeros(N,nSteps); v = zeros(N,nSteps); a = zeros(N,nSteps);
    ttc = inf(N,nSteps);
    vInit = 0.9*v0;
    x(:,1) = -(0:N-1)'*(gap0 + cfg.L);
    v(:,1) = vInit;

    % --- Leader speed profile: smooth noise + random braking events ---
    leadV = leaderProfile(nSteps, dt, vInit, leadVol, bMax);

    crash = false;
    for n = 1:nSteps-1
        % leader follows prescribed speed
        v(1,n+1) = leadV(n+1);
        a(1,n)   = (v(1,n+1) - v(1,n))/dt;
        x(1,n+1) = x(1,n) + v(1,n)*dt;

        % followers: IDM
        i  = 2:N;
        s  = x(i-1,n) - x(i,n) - cfg.L;                 % bumper gap
        sP = max(s .* (1 + sigPerc*randn(N-1,1)), 0.1);  % perceived gap
        dv = v(i,n) - v(i-1,n);                          % approach speed
        sStar = s0 + max(0, v(i,n).*Thw(i) + ...
                v(i,n).*dv ./ (2*sqrt(aMax(i).*bComf(i))));
        acc = aMax(i) .* (1 - (v(i,n)/v0).^4 - (sStar./sP).^2);
        acc = min(max(acc, -bMax), aMax(i));             % physical limits
        a(i,n) = acc;

        v(i,n+1) = max(v(i,n) + acc*dt, 0);
        x(i,n+1) = x(i,n) + v(i,n)*dt + 0.5*acc*dt^2;

        % TTC (only when closing in on the vehicle ahead)
        closing = dv > 0.01;
        tmp = inf(N-1,1);
        tmp(closing) = s(closing) ./ dv(closing);
        ttc(i,n) = tmp;

        % collision handling: flag and match leader speed
        coll = s < 0.5;
        if any(coll)
            crash = true;
            idx = i(coll);
            v(idx,n+1) = min(v(idx,n+1), v(idx-1,n+1));
        end
    end

    % --- Surrogate safety measures (followers only) ---
    tf = ttc(2:end,:);
    tf = tf(:, 1:end-1);
    out.minTTC     = min(tf(:));
    out.TET        = sum(tf(:) < cfg.ttcThresh)*dt / (N-1);   % per vehicle [s]
    hb = a(2:end,1:end-1) < cfg.hardBrake;
    onset = hb & ~[false(N-1,1), hb(:,1:end-1)];             % count events
    out.nHardBrake = sum(onset(:));
    out.speedStd   = mean(std(v,0,1));                       % cross-platoon std
    out.meanSpeed  = mean(v(:));
    out.crash      = double(crash);
    out.v = v; out.ttc = ttc; out.a = a;
end

function lv = leaderProfile(nSteps, dt, vBase, vol, bMax)
    % Smooth stochastic speed variation (low-pass filtered noise)
    noise = randn(1,nSteps);
    tau   = 8;  alpha = dt/tau;
    sm    = filter(alpha, [1, alpha-1], noise);
    sm    = sm/std(sm);
    lv    = vBase + vol*sm;

    % Random hard-braking events by the leader
    nEvt = poissrndSimple(1.5);
    for e = 1:nEvt
        n0   = randi([round(20/dt), nSteps-round(30/dt)]);
        dur  = round((2 + 2*rand)/dt);
        decel = min(2 + 2.5*rand, bMax);                     % 2-4.5 m/s^2
        for n = n0:min(n0+dur, nSteps)
            lv(n) = max(lv(n) - decel*dt*(n-n0), 0.5*vBase);
        end
    end
    lv = max(lv, 3);
end

function k = poissrndSimple(lambda)
    % Poisson sampler without the Statistics Toolbox (Knuth)
    L = exp(-lambda); k = 0; p = 1;
    while true
        p = p*rand; if p <= L, break; end
        k = k + 1;
    end
end
