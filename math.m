clear; clc; close all;

[x, fs] = audioread('tone.mp3');
if size(x, 2) > 1
    x = mean(x, 2);
end
x = x(:);

sec = min(2, length(x) / fs);
N_clip = max(1, min(length(x), round(sec * fs)));
clean = x(1:N_clip);
clean = clean(:);

t = (0:length(clean)-1) / fs;
t = t(:);

figure;
plot(t, clean);
xlabel('Time (s)');
ylabel('Amplitude');
title('Part 0: Audio Waveform');
grid on;

T_target = 0.05;
N_short = max(1, min(length(clean), round(T_target * fs)));
short_piece = clean(1:N_short);
short_piece = short_piece(:);
T = length(short_piece) / fs;
t_short = (0:length(short_piece)-1) / fs;
t_short = t_short(:);
w0 = 2 * pi / T;

N = 50;
a0 = (2 / T) * trapz(t_short, short_piece);
a0 = a0(1);
an = zeros(1, N);
bn = zeros(1, N);

for n = 1:N
    c_val = trapz(t_short, short_piece .* cos(n * w0 * t_short));
    s_val = trapz(t_short, short_piece .* sin(n * w0 * t_short));
    an(n) = (2 / T) * c_val(1);
    bn(n) = (2 / T) * s_val(1);
end

An = hypot(an, bn);
phi_n = atan2(-bn, an);

figure;
stem(1:N, An, 'filled');
xlabel('Harmonic Number (n)');
ylabel('Amplitude A_n');
title('Part 1: Amplitude Spectrum');
grid on;

harmonics_list = [2, 10, 50];
figure;
for idx = 1:length(harmonics_list)
    K_h = min(harmonics_list(idx), N);
    rec = (a0 / 2) * ones(size(t_short));
    for n = 1:K_h
        rec = rec + an(n) * cos(n * w0 * t_short) + bn(n) * sin(n * w0 * t_short);
    end
    subplot(length(harmonics_list), 1, idx);
    plot(t_short, short_piece, 'b', 'LineWidth', 1.2); hold on;
    plot(t_short, rec, 'r--', 'LineWidth', 1.2);
    legend('Original', sprintf('%d Harmonics', K_h));
    xlabel('Time (s)');
    ylabel('Amplitude');
    grid on;
end

f_max = min(4000, fs / 2);
f_vec = 0:5:f_max;
X_trapz = zeros(size(f_vec));

for k = 1:length(f_vec)
    f = f_vec(k);
    integrand = clean .* exp(-1j * 2 * pi * f * t);
    val_t = trapz(t, integrand);
    X_trapz(k) = val_t(1);
end

L = length(clean);
X_fft = fft(clean);
f_fft = (0:L-1) * (fs / L);

pos_idx = f_fft <= f_max;
f_fft_pos = f_fft(pos_idx);
X_fft_pos = X_fft(pos_idx);

figure;
plot(f_vec, abs(X_trapz), 'b', 'LineWidth', 1.2); hold on;
plot(f_fft_pos, abs(X_fft_pos), 'r--', 'LineWidth', 1);
xlabel('Frequency (Hz)');
ylabel('|X(f)|');
legend('trapz', 'fft');
title('Part 2: Spectrum Comparison');
xlim([0 f_max]);
grid on;

noise_level = 0.05;
noisy = clean + noise_level * randn(size(clean));

fc = min(1500, 0.8 * (fs / 2));
N_full = length(noisy);
f_full = (-floor(N_full/2):ceil(N_full/2)-1) * (fs / N_full);
f_full = f_full(:);
H = double(abs(f_full) <= fc);

X_noisy = fft(noisy);
X_noisy_shifted = fftshift(X_noisy);
Y_shifted = X_noisy_shifted .* H;
filtered = real(ifft(ifftshift(Y_shifted)));

snr_before = 10 * log10(sum(clean.^2) / sum((noisy - clean).^2));
snr_after  = 10 * log10(sum(clean.^2) / sum((filtered - clean).^2));
fprintf('SNR before filtering: %.2f dB\n', snr_before);
fprintf('SNR after filtering:  %.2f dB\n', snr_after);

n_show = min(400, length(clean));
figure;
subplot(3,1,1); plot(t(1:n_show), clean(1:n_show)); title('Clean'); grid on;
subplot(3,1,2); plot(t(1:n_show), noisy(1:n_show)); title('Noisy'); grid on;
subplot(3,1,3); plot(t(1:n_show), filtered(1:n_show)); title('Filtered'); grid on;

X_comp_full = fft(clean);
K_values = [5, 15, 30, 60, 120, 250, 500, 1000];
rel_error = zeros(size(K_values));

[~, sort_idx] = sort(abs(X_comp_full), 'descend');

for i = 1:length(K_values)
    K = min(K_values(i), length(X_comp_full));
    X_keep = zeros(size(X_comp_full));
    top_idx = sort_idx(1:K);
    X_keep(top_idx) = X_comp_full(top_idx);
    
    x_rec = real(ifft(X_keep));
    rel_error(i) = norm(clean - x_rec) / norm(clean);
end

figure;
plot(K_values, rel_error, '-o', 'LineWidth', 1.5);
xlabel('Number of Kept Coefficients (K)');
ylabel('Relative Error');
title('Part 4: Compression Relative Error vs. K');
grid on;