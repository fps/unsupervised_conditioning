@info "Setting up model..."

include("film.jl")

n_freqs = 100

encoder_activation = Flux.leakyrelu
# encoder_activation = Flux.rrelu

m_encoder = Flux.Chain(
    Flux.Dense(n_freqs => 64),
    Flux.SkipConnection(
        Flux.Chain([ Flux.Dense(64 => 64, encoder_activation) for n in 1:3 ]...),
        (mx, x) -> mx .+ x
    ),
    Flux.Dense(64 => 32, encoder_activation),
    Flux.Dense(32 => 16, encoder_activation),
    Flux.Dense(16 => 8, encoder_activation),
    Flux.Dense(8 => 3),
) |> dev


conv(k) = Flux.Conv((3,), 16=>16, Flux.leakyrelu, dilation=2^k)

skipped(m, n) = if m == 1; conv(n - m); else; Flux.Chain(Flux.SkipConnection(skipped(m-1, n), (mx, x) -> 5f-1 .* (mx .+ x[(size(x, 1) - size(mx, 1) + 1):end, :, :])), conv(n - m)); end


SeperableConv(channels, dilation, activation) = Flux.Chain(
    Flux.Conv((3,), channels => channels, groups = channels, dilation = dilation),
    Flux.Conv((1,), channels => channels, groups = 3),
    Flux.Conv((1,), channels => channels, groups = 2),
    Flux.Conv((1,), channels => channels, activation, groups = 3))

channels = 16
m_amp = Flux.Chain(
    Flux.Conv((1, ), 4 => channels),

    # #=
    Flux.SkipConnection(Flux.Chain([Flux.Conv((3,), channels => channels, Flux.leakyrelu, dilation=2^(k-1)) for k in 1:10 ]...), (mx, x) -> (mx .+ x[(size(x, 1) - size(mx, 1) + 1):end, :, :])),
    [Flux.Conv((3,), channels => channels, Flux.leakyrelu, dilation=2^(k-1)) for k in 1:10 ]...,

    # =#

    #=
    ux.SkipConnection(
        Flux.Chain([Flux.Chain(Flux.Conv((3,), channels => channels, groups=channels, dilation=2^(k-1)), Flux.Conv((1,), channels => channels, groups=div(channels,2)), Flux.Conv((1,), channels => channels, groups=div(channels, 3), Flux.leakyrelu)) for k in 1:10 ]...), (mx, x) -> (mx .+ x[(size(x, 1) - size(mx, 1) + 1):end, :, :])),
    ux.Chain([Flux.Chain(Flux.Conv((3,), channels => channels, groups=channels, dilation=2^(k-1)), Flux.Conv((1,), channels => channels, groups=div(channels, 2)), Flux.Conv((1,), channels => channels, groups=div(channels, 3), Flux.leakyrelu)) for k in 1:10 ]...),
    =#

    #=
    Flux.SkipConnection(
        Flux.Chain([Flux.Chain(Flux.Conv((3,), channels => channels, groups=channels, dilation=2^(k-1)), Flux.Conv((1,), channels => channels, groups=2), Flux.Conv((1,), channels => channels, groups=3, Flux.leakyrelu)) for k in 1:10 ]...), (mx, x) -> (mx .+ x[(size(x, 1) - size(mx, 1) + 1):end, :, :])),
Flux.Chain([Flux.Chain(Flux.Conv((3,), channels => channels, groups=channels, dilation=2^(k-1)), Flux.Conv((1,), channels => channels, groups=2), Flux.Conv((1,), channels => channels, groups=3, Flux.leakyrelu)) for k in 1:10 ]...),
    =#

    #=
    Flux.SkipConnection(
        Flux.Chain([SeperableConv(channels, 2^(k-1), Flux.leakyrelu) for k in 1:5]...),
        (mx, x) -> (mx .+ x[(size(x, 1) - size(mx, 1) + 1):end, :, :])
    ),
    Flux.Chain([SeperableConv(channels, 2^(k-1), Flux.leakyrelu) for k in 1:5]...),
    =#
    
    Flux.Conv((1,), channels => 1)
) |> dev


#=
m_amp = Flux.Chain(
    Flux.Conv((1, ), 4 => 16),
    skipped(10, 10),
    skipped(10, 10),
    Flux.Conv((1,), 16 => 1)
) |> dev
=#

# m_amp = NeuralAmpModeler.Wavenet.A1.Standard(4) |> dev

m_amp_offset = 48000 - size(m_amp(dev(randn(Float32, 48000, 4, 1))), 1)

@info "m_amp_offset: $m_amp_offset"


@info "Setting up optimizer..."

lr = 1f-4

opt = Flux.setup(Flux.Adam(lr), [m_encoder, m_amp])
# opt = Flux.setup(Flux.AdamW(;eta=lr, lambda=0.1), [m_encoder, m_amp])

LS = LogSpectrum.LogSpectrum(DSP.Windows.hann(m_amp_offset), 48000, 20, 10000, n_freqs)

epoch = 1

losses = []

@info "Done."

# Flux.adjust!(opt[1], 2f-5)

