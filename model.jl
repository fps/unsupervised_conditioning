@info "Setting up model..."

rng = Random.default_rng()
Random.seed!(rng, 0)

n_freqs = 100

#=
conv(k) = Lux.Conv((3,), 16=>16, Lux.leakyrelu, dilation=2^k)

skipped(m, n) = if m == 1; conv(n - m); else; Lux.Chain(Lux.SkipConnection(skipped(m-1, n), (mx, x) -> 5f-1 .* (mx .+ x[(size(x, 1) - size(mx, 1) + 1):end, :, :])), conv(n - m)); end
=#

channels = 16
m_amp = Lux.Chain(
    Lux.Conv((1, ), 4 => channels),
    Lux.SkipConnection(Lux.Chain([Lux.Conv((3,), channels => channels, Lux.leakyrelu, dilation=2^(k-1)) for k in 1:10 ]...), (mx, x) -> (mx .+ x[(size(x, 1) - size(mx, 1) + 1):end, :, :])),
    [Lux.Conv((3,), channels => channels, Lux.leakyrelu, dilation=2^(k-1)) for k in 1:10 ]...,
    Lux.Conv((1,), channels => 1)
)

amp_ps, amp_st = Lux.setup(rng, m_amp) 

offset_test_input = randn(Float32, 48000, 4, 1) 
m_amp_offset = 48000 - size(m_amp(offset_test_input, amp_ps, amp_st)[1], 1)

#=
m_amp = Lux.Chain(
    Lux.Conv((1, ), 4 => 16),
    skipped(10, 10),
    skipped(10, 10),
    Lux.Conv((1,), 16 => 1)
) |> dev
=#

# m_amp = NeuralAmpModeler.Wavenet.A1.Standard(4) |> dev


@info "m_amp_offset: $m_amp_offset"


encoder_activation = Lux.leakyrelu
# encoder_activation = Lux.rrelu

m_encoder = Lux.Chain(
    Lux.Dense(n_freqs => 64),
    Lux.SkipConnection(
        Lux.Chain(
            Lux.Dense(64 => 64, encoder_activation),
            Lux.Dense(64 => 64, encoder_activation),
            Lux.Dense(64 => 64, encoder_activation),
        ), (mx, x) -> mx .+ x),
    Lux.Dense(64 => 32, encoder_activation),
    Lux.Dense(32 => 16, encoder_activation),
    Lux.Dense(16 => 8, encoder_activation),
    Lux.Dense(8 => 3),
    # x -> permutedims(repeat(x, 1, 1, 2 * m_amp_offset), (3, 1, 2))
)

struct Combined{L1, L2} <: Lux.LuxCore.AbstractLuxContainerLayer{(:encoder, :amp)}
    encoder::L1
    amp::L2
end

function(c::Combined)(spec1, spec2, x2, ps, st)
    encoded1, st_encoder = c.encoder(spec1, ps.encoder, st.encoder)
    encoded2, st_encoder = c.encoder(spec2, ps.encoder, st.encoder)

    mean_encoded = 5f-1 * (encoded1 .+ encoded2)

    processed, st_amp = c.amp(cat(x2, permutedims(repeat(mean_encoded, 1, 1, 2 * m_amp_offset), (3, 1, 2)), dims=2), ps.amp, st.amp)
    
    (encoded1, encoded2, processed), (encoder = st_encoder, amp = st_amp)
end

m = Combined(m_encoder, m_amp)

ps, st = Lux.setup(rng, m) |> dev

train_state = Lux.Training.TrainState(m, ps, st, Optimisers.Adam(2f-4))

@info "Setting up optimizer..."

lr = 1f-4

# opt = Lux.setup(Optimisers.Adam(lr), [m_encoder, m_amp])
# opt = Lux.setup(Lux.AdamW(;eta=lr, lambda=0.1), [m_encoder, m_amp])

LS = LogSpectrum.LogSpectrum(DSP.Windows.hann(m_amp_offset), 48000, 20, 10000, n_freqs)

epoch = 1

losses = []
stats = []

@info "Done."

# Lux.adjust!(opt[1], 2f-5)

