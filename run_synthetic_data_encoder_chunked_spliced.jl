@info "Training..."

batchsize = 2^5

sigreg_test_points = dev(Float32.(collect(range(-5, 5, 17))))
sigreg_N_slices = 16

train_amp = true

n_epochs = 3000
n_warmup = 50
n_encoder_only = 10

lr_encoder_max = 5f-5
lr_encoder_min = 1f-6

lr_amp_max = 5f-4
lr_amp_min = 1f-5

lr_encoder = Float32.(cat(range(lr_encoder_min, lr_encoder_max, n_warmup), range(lr_encoder_max, lr_encoder_min, n_epochs-n_warmup), dims=1))
lr_amp = Float32.(cat(zeros(n_encoder_only), range(lr_amp_min, lr_amp_max, n_warmup), lr_amp_max * ones(n_epochs-n_warmup-n_encoder_only), dims=1))

m_encoder_compiled = Reactant.@compile m.encoder(chunks[5]|> dev, ps.encoder, st.encoder)

mseloss = Lux.MSELoss()

@info "Setting up loss function..."
function loss(m, ps, st, data)
    # x1, y1, x2, y2, y1_spec, y2_spec, supervision1, supervision2, validation1, validation2 = data

    out, st = m(data.spec1, data.spec2, data.x2, ps, st)
    # out, _ = m(data[5], data[6], data[3], ps, st)
    
    encoded1 = out[1]
    encoded2 = out[2]
    processed = out[3]

    l_supervision = 0 
    l_similarity = 0
    l_mse = 0
    l_validation = 0
    
    l_limits = Statistics.mean((min.(1f0, max.(-1f0, encoded1)) .- encoded1).^2) + Statistics.mean((min.(1f0, max.(-1f0, encoded2)) .- encoded2).^2)

    # l_supervision += 1f2 * Statistics.mean((supervision1[1:1,:] .* encoded1 .- supervision1[2:4, :]).^2)
    l_supervision += 1f1 * mseloss(data.supervision1[1:1,:] .* encoded1, data.supervision1[2:4, :])

    l_similarity += 1f-1 * mseloss(encoded1, encoded2)

    validation2 = reshape(data.validation2, 1, 1, batchsize)
    
    l_mse = 1f0 * mseloss((1f0 .- data.validation2) .* data.y2[(1+m_amp_offset):end, :, :], (1f0 .- data.validation2) .* processed)
    l_validation = 1f0 * mseloss(data.validation2 .* data.y2[(1+m_amp_offset):end, :, :], data.validation2 .* processed)
    
    (
        l_supervision + l_similarity + l_mse + l_limits,
        st,
        (
            l_mse,
            l_validation,
            l_limits,
            l_supervision
        )
    )
    
end

@info "Entering training loop..."
while true  
    # for epoch in 1:length(lr_amp)
    global epoch
    global losses
    global losses_mse
    global train_amp
    global train_state
    global stats

    data_loader = MLUtils.DataLoader(chunks, batchsize=batchsize, shuffle=true, partial=false) |> dev

    epoch_losses = []
    epoch_stats = []

    # Flux.adjust!(opt[1], lr_encoder[epoch])
    # Flux.adjust!(opt[2], lr_amp[epoch])

    train_amp = epoch > n_encoder_only
    
    for data in ProgressBars.ProgressBar(data_loader)
        _, train_loss, train_stats, train_state = Lux.Training.single_train_step!(Lux.AutoEnzyme(), loss, data, train_state; return_gradients=Val(false))

        push!(epoch_losses, train_loss)
        push!(epoch_stats, train_stats)
    end

    push!(losses, Statistics.mean(epoch_losses))
    push!(stats, Statistics.mean([epoch_stats[n][d] for d in 1:length(epoch_stats[1]), n in 1:length(epoch_stats)], dims=2))

    UnicodePlots.lineplot(log10.(losses), width=:auto) |> display

    for d in 1:length(stats[1])
        UnicodePlots.lineplot(log10.([stats[n][d] for n in 1:length(stats)]), width=:auto) |> display
    end

    encoded = m_encoder_compiled(chunks.spec1 |> dev, train_state.parameters.encoder, train_state.states.encoder)[1] |> cpu
    
    for n in 1:3
        UnicodePlots.lineplot(encoded[n,:], width=:auto, ylim=[-1.1, 1.1], xlim=[1, size(encoded, 2)]) |> display
    end

    GC.gc()
    
    epoch += 1
    if epoch >= n_epochs
        break
    end
end
