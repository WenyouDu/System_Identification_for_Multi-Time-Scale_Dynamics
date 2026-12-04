% STEP_SS_Val.m
% =========================================================================
% Order selection for the n4sid state-space baseline on the validation set.
% Reuses the models in ./STEP_Model; metrics identical to STEP_SS_Test.m.
%
% Input : Step_Validata_Data_Nolinear.xls (col 1 = time, 2-7 = inputs,
%         8-10 = outputs), and Data/Step_Train_Data_Nolinear.mat for
%         normalization statistics.
% Output: ../results_matlab/ss_STEP_val_metrics.csv
% Requires: System Identification Toolbox
% =========================================================================

scriptDir = fileparts(mfilename('fullpath'));
baseDir   = fullfile(scriptDir, '..');
tr = load(fullfile(baseDir, 'Data', 'Step_Train_Data_Nolinear.mat'));

valXls = fullfile(scriptDir, '..', '..', 'Step_Benchmark_Predict', ...
    'Step_Dataset', 'Step_Validata_Data_Nolinear.xls');
if ~exist(valXls, 'file')
    error('Validation data not found: %s', valXls);
end
M = readmatrix(valXls);
if any(isnan(M(1, :)))
    M(1, :) = [];
end
if size(M, 1) > 8000
    M = M(1:8000, :);
end
U = M(:, 2:7);
Y = M(:, 8:10)';

Ytr = tr.Train_targets_Nolinear;
ymin = min(Ytr, [], 2);
ymax = max(Ytr, [], 2);
span = ymax - ymin;
span(span < 1e-12) = 1;
Y_norm = (Y - ymin) ./ span;

Ts = 1;
FS = 1000;

orders = 1:15;
STEP_Res = zeros(numel(orders), 8);

fprintf('order  R2(glob)  R2(ch mean)  RMSE       MAE        NRMSE      FreqErr    AvgAbs\n');
for k = 1:numel(orders)
    o = orders(k);
    S = load(fullfile(scriptDir, 'STEP_Model', sprintf('ss%d_Nolinear.mat', o)));
    model = S.model;
    model_d = c2d(model, Ts, 'zoh');
    sim_out = sim(model_d, iddata([], U, Ts));
    Y_hat = sim_out.OutputData';
    Y_hat_norm = (Y_hat - ymin) ./ span;

    [r2_glob, r2_ch, rmse_ch, mae_ch, nrmse_ch, ferr_ch, aad_ch] = ...
        compute_metrics_py(Y_norm, Y_hat_norm, FS);
    fprintf('%5d  %.4f     %.4f      %.5f  %.5f  %.5f  %.5f  %.5f\n', ...
        o, r2_glob, mean(r2_ch), mean(rmse_ch), mean(mae_ch), ...
        mean(nrmse_ch), mean(ferr_ch), mean(aad_ch));
    STEP_Res(k, :) = [o, r2_glob, mean(r2_ch), mean(rmse_ch), mean(mae_ch), ...
        mean(nrmse_ch), mean(ferr_ch), mean(aad_ch)];
end

[bestR2, idx] = max(STEP_Res(:, 2));
fprintf('\nbest order by validation R2: %d  (R2 = %.4f)\n', STEP_Res(idx, 1), bestR2);

outDir = fullfile(baseDir, 'results_matlab');
if ~exist(outDir, 'dir'), mkdir(outDir); end
T = array2table(STEP_Res, 'VariableNames', ...
    {'order','R2glob','R2ch','RMSE','MAE','NRMSE','FreqErr','AvgAbs'});
writetable(T, fullfile(outDir, 'ss_STEP_val_metrics.csv'));

function [r2_glob, r2_ch, rmse_ch, mae_ch, nrmse_ch, ferr_ch, aad_ch] = ...
    compute_metrics_py(y_true, y_pred, fs)
diff = y_true - y_pred;
rmse_ch = sqrt(mean(diff.^2, 2));
mae_ch  = mean(abs(diff), 2);
span = max(y_true, [], 2) - min(y_true, [], 2);
span(span < 1e-12) = 1;
nrmse_ch = rmse_ch ./ span;
n = size(y_true, 2);
half = 1:floor(n/2)+1;
fft_pred = fft(y_pred, n, 2); fft_pred = fft_pred(:, half);
fft_true = fft(y_true, n, 2); fft_true = fft_true(:, half);
ferr_ch = mean(abs(real(fft_pred) - real(fft_true)) + ...
               abs(imag(fft_pred) - imag(fft_true)), 2);
freqs = (0:floor(n/2)) * fs / n;
mask  = (freqs >= 1) & (freqs <= 100);
ratio = max(min(abs(fft_pred) ./ max(abs(fft_true), 1e-12), 1e2), 1e-2);
aad_ch = mean(abs(20 * log10(ratio(:, mask))), 2);
ss_res = sum(diff.^2, 2);
ss_tot = sum((y_true - mean(y_true, 2)).^2, 2);
r2_ch = zeros(size(y_true, 1), 1);
ok = ss_tot > 0;
r2_ch(ok) = 1 - ss_res(ok) ./ ss_tot(ok);
r2_ch(~ok) = NaN;
r2_glob = mean(r2_ch);
end
