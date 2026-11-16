% Regenerate Table 3 of Ibrahim et al., Sci Rep 15: 21539 (2025), doi:10.1038/s41598-025-06552-2,
% ("The weight and Bias of hidden and output layers for 32 neurons") from MATLAB's default random
% stream (rng('default'), the same as rng(0)).  Runs in MATLAB and in GNU Octave.
%
%   T                          z = randn(96,1);  T = z(65:96)
%   Tc Vc Tm dHm Molality      x = 2*rand(568,1) - 1;  W = reshape(x(310:469), 32, 5);
%                              W = 2.8 * W ./ sqrt(sum(W.^2, 2))
%   Hidden layer Bias          2.8 * linspace(-1,1,32)' .* sign(W(:,1))
%   phi, gamma, a_w            reshape(x(470:565), 3, 32)'
%   Output layer Bias          x(566:568)
%
% T and the rest are two reads of the same default stream (each starts from rng('default')).
% MATLAB uses its own randn and rand.  Octave's randn is a different algorithm, so there the
% Mersenne Twister state of rng('default') (mt19937_seed5489_state.txt: 624 words and a position
% line) is loaded into zig_randn_from_state.m (MATLAB's ziggurat) and into rand('state', ...).
%
% Every cell is compared as printed text: sprintf('%.4f', generated) must equal the printed cell.

if exist('OCTAVE_VERSION', 'builtin')
  z = zig_randn_from_state(96, 'mt19937_seed5489_state.txt');
  rand('state', load('mt19937_seed5489_state.txt'));
  u = rand(568, 1);
else
  rng('default'); z = randn(96, 1);
  rng('default'); u = rand(568, 1);
end
x = 2 * u - 1;

W = reshape(x(310:469), 32, 5);
W = 2.8 * W ./ sqrt(sum(W .^ 2, 2));
bias = 2.8 * linspace(-1, 1, 32)' .* sign(W(:, 1));
LW = reshape(x(470:565), 3, 32)';
gen = [W, z(65:96), bias, LW];                  % 32 x 10: Tc Vc Tm dHm Molality T bias phi gamma a_w
ob = x(566:568);

pub = dlmread('table3_weights_biases.csv', ',', 1, 0);   % header row skipped; columns: Neuron, 10 above, Output bias
names = {'Tc','Vc','Tm','dHm','Molality','T','Hidden layer Bias','phi','gamma','a_w'};
tot = 0; ok = 0;
for c = 1:10
  n = 0;
  for i = 1:32
    tot = tot + 1;
    if strcmp(sprintf('%.4f', gen(i, c)), sprintf('%.4f', pub(i, c + 1))), ok = ok + 1; n = n + 1; end
  end
  printf('%s: %d of 32 cells reproduced\n', names{c}, n);
end
n = 0;
for i = 1:3
  tot = tot + 1;
  if strcmp(sprintf('%.4f', ob(i)), sprintf('%.4f', pub(i, 12))), ok = ok + 1; n = n + 1; end
end
printf('Output layer Bias: %d of 3 cells reproduced\n', n);
printf('%d of %d cells of Table 3 reproduced at the printed 4 decimals (neuron index not counted)\n', ok, tot);
