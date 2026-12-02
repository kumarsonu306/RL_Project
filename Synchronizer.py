import numpy as np
import matplotlib.pyplot as plt


# RRC PULSE

def rrc_filter(beta, sps, span):
    t = np.arange(-span*sps, span*sps + 1) / sps
    h = np.zeros(len(t))

    for i, x in enumerate(t):
        if x == 0:
            h[i] = 1 - beta + 4*beta/np.pi

        elif abs(abs(4*beta*x) - 1) < 1e-10:
            h[i] = (beta/np.sqrt(2)) * (
                (1 + 2/np.pi)*np.sin(np.pi/(4*beta))
                + (1 - 2/np.pi)*np.cos(np.pi/(4*beta))
            )

        else:
            h[i] = (
                np.sin(np.pi*x*(1-beta))
                + 4*beta*x*np.cos(np.pi*x*(1+beta))
            ) / (np.pi*x*(1-(4*beta*x)**2))

    return h / np.sqrt(np.sum(h**2))


# ---------------- LINEAR INTERPOLATION ----------------

def interpolate(signal, t):
    return np.interp(t, np.arange(len(signal)), signal,
                     left=0, right=0)


# ---------------- TRANSMITTER ----------------

def transmitter(bits, sps, pulse):
    symbols = 2*bits - 1

    upsampled = np.zeros(len(symbols)*sps)
    upsampled[::sps] = symbols

    tx_signal = np.convolve(upsampled, pulse)

    return symbols, tx_signal


# ---------------- CHANNEL ----------------

def channel(signal, delay, snr_db):
    n = np.arange(len(signal))

    delayed = np.interp(n-delay, n, signal,
                        left=0, right=0)

    power = np.mean(delayed**2)
    noise_power = power / (10**(snr_db/10))

    noise = np.sqrt(noise_power) * np.random.randn(len(signal))

    return delayed + noise


# ---------------- TIMING RECOVERY ----------------

def timing_recovery(signal, sps, start, kp, ki, num_symbols=None):

    t = float(start)
    prev_t = t - sps
    prev_sample = interpolate(signal, prev_t)
    integrator = 0.0

    samples = []
    errors = []
    residual_offsets = []

    while t + 1 < len(signal):
        if num_symbols is not None and len(samples) >= num_symbols:
            break

        midpoint = interpolate(signal, 0.5*(prev_t + t))
        current = interpolate(signal, t)

        # Gardner timing error: e = (y[k] - y[k-1]) * y[k-1/2]
        error = (current - prev_sample) * midpoint

        integrator -= ki*error
        correction = -kp*error + integrator

        residual_offsets.append(t - (start + len(samples)*sps))
        samples.append(current)
        errors.append(error)

        prev_t = t
        prev_sample = current
        t += sps + correction

    return (np.array(samples),
            np.array(errors),
            np.array(residual_offsets))


# ---------------- MAIN SIMULATION ----------------

np.random.seed(10)

N = 4000
sps = 8
beta = 0.35
span = 6
snr_db = 20

bits = np.random.randint(0, 2, N)

pulse = rrc_filter(beta, sps, span)

symbols, tx = transmitter(bits, sps, pulse)

offsets = [0, 0.1, 0.2, 0.3, 0.4]

kp = 0.05
ki = 0.0005

# Combined TX and RX filter group delay
group_delay = len(pulse) - 1

plt.figure(figsize=(10, 5))

for offset in offsets:

    delay = offset*sps

    rx = channel(tx, delay, snr_db)
    matched = np.convolve(rx, pulse)

    start = group_delay

    recovered, errors, residual = timing_recovery(
        matched, sps, start, kp, ki, num_symbols=N
    )

    # residual was measured from the nominal grid; the true best sampling
    # instant is shifted by the channel delay, so subtract it
    residual = residual - delay

    # BER (sample k corresponds to bit k), skipping the first 500 symbols
    detected = (recovered > 0).astype(int)
    v = min(len(detected), N)
    ber = np.mean(detected[500:v] != bits[500:v])
    print(f"Offset = {offset:.1f} Ts, BER (after 500 symbols) = {ber:.6f}")

    plt.plot(residual, label=f"Initial offset = {offset} Ts")

plt.axhline(0, color='black', linestyle='--')
plt.xlabel("Symbol Index")
plt.ylabel("Remaining Timing Offset (ADC samples)")
plt.title("Timing Offset Correction")
plt.legend()
plt.grid()
plt.savefig("timing_offset_correction.png", dpi=300, bbox_inches="tight")
plt.show()
