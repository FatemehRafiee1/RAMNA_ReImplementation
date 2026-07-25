from __future__ import annotations
from dataclasses import dataclass


# ---------------------------------------------------------------------
# Flight coefficients -- Eq. (6), Section V-B
# ---------------------------------------------------------------------
K_TAKEOFF_LAND_J = 3916.08   # Joules, fixed cost of one takeoff+landing cycle
K_H_FLIGHT_J_PER_M = 39.16   # Joules per meter of horizontal flight


def flight_energy(distance_m: float) -> float:
    """
    Ef(d) = k_takeoff_land + d * k_h_flight   (Eq. 6)

    Energy in Joules required to fly a UAV a horizontal distance
    `distance_m`, including one takeoff and one landing.
    Returns 0 if distance is 0 (i.e. the UAV doesn't move / swap in place).
    """
    if distance_m <= 0:
        return 0.0
    return K_TAKEOFF_LAND_J + distance_m * K_H_FLIGHT_J_PER_M


# ---------------------------------------------------------------------
# Communication coefficients -- Table II, Section V-C
# ---------------------------------------------------------------------
C_BASELINE_W = 7.41  # idle baseline power (Watts), all UAVs, all the time

# k_{op, tech} in [W / Mbps]
K_WIFI_RX = 0.071
K_WIFI_TX = 0.142
K_5G_RX = 0.010
K_5G_TX = 0.093


@dataclass
class RadioCoefficients:
    k_rx: float
    k_tx: float


LAN_RADIO = RadioCoefficients(k_rx=K_WIFI_RX, k_tx=K_WIFI_TX)   # Wi-Fi
WAN_RADIO = RadioCoefficients(k_rx=K_5G_RX, k_tx=K_5G_TX)       # 5G


def communication_power(a_vi_users_load: float, m_tx: float, m_rx: float,
                         is_gateway: bool) -> float:

    radio = WAN_RADIO if is_gateway else LAN_RADIO
    forwarding_power = (radio.k_rx + radio.k_tx) * m_tx * a_vi_users_load \
                      + (radio.k_rx + radio.k_tx) * m_rx * a_vi_users_load
    return forwarding_power + C_BASELINE_W


def communication_energy(a_vi_users_load: float, m_tx: float, m_rx: float,
                          is_gateway: bool, duration_s: float) -> float:
    """Energy (Joules) = power (W) * duration (s)."""
    return communication_power(a_vi_users_load, m_tx, m_rx, is_gateway) * duration_s


if __name__ == "__main__":
    # Sanity checks against the paper's own numbers.
    print("Flight cost sanity check (paper measured ~2.0m, 44.5m, 86.6m trips):")
    for d in [2.0, 44.5, 86.6]:
        e = flight_energy(d)
        print(f"  d={d:6.1f} m -> Ef = {e:10.2f} J  ({e/2664:.3f} pp of battery)")
    # Paper's measured mean-per-trip: 1.64pp, 1.85pp, 2.88pp -- our model
    # uses the *regression-fit* coefficients, so small deviation is expected.

    print()
    print("Idle power should equal Cb = 7.41 W:")
    print(f"  communication_power(a=0, ...) = {communication_power(0, 1, 1, False):.2f} W")

    print()
    print("Example: gateway UAV serving a(v)=78 users, mTx=mRx=1 Mbps:")
    p = communication_power(78, m_tx=1, m_rx=1, is_gateway=True)
    print(f"  power = {p:.2f} W")