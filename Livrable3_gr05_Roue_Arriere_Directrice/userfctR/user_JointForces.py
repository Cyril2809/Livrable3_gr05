# -*- coding: utf-8 -*-
import numpy as np

def user_JointForces(mbs_data, tsim):

    # Activation des systèmes de sécurité
    enable_esp = True
    enable_abs = True

    mbs_data.Qq[:] = 0.0
    um   = mbs_data.user_model
    mode = um.get('simulation', 'MRU')

    jid_X = mbs_data.joint_id["T1_chassis"]
    v_veh = mbs_data.qd[jid_X]

    # Crémaillères avant et arrière (4WS)
    jid_dir    = mbs_data.joint_id["T2_barre_direction"]
    jid_dir_ar = mbs_data.joint_id["T2_barre_direction_AR"]

    wheels_rear = [mbs_data.joint_id["R2_Roue_AR_G"], mbs_data.joint_id["R2_Roue_AR_D"]]
    try:
        wheels_front = [mbs_data.joint_id["R2_Roue_AV_G"], mbs_data.joint_id["R2_Roue_AV_D"]]
    except KeyError:
        wheels_front = []

    q_target       = 0.0
    torque_rear    = 0.0
    torque_front   = 0.0
    force_freinage = -500.0

    # --- Mémoire persistante du pilote ---
    if 'has_rolled' not in um:
        um['has_rolled'] = False
    if 'is_stopped' not in um:
        um['is_stopped'] = False

    # La simulation "commence vraiment" une fois qu'on dépasse 5 m/s
    if v_veh > 5.0:
        um['has_rolled'] = True

    # Arrêt propre si la voiture s'est immobilisée après avoir roulé
    if um['has_rolled'] and v_veh < 2.0:
        um['is_stopped'] = True
        mbs_data.flag_stop = 1
        if 'stop_msg_printed' not in um:
            print(f"\n Véhicule arrêté à t = {tsim:.2f}s. Fin de la simulation ordonnée.")
            um['stop_msg_printed'] = True

    # --- Détection de blocage de roue (diagnostic) ---
    if 'warning_printed' not in um:
        um['warning_printed'] = False

    jid_wheel_ar_g = mbs_data.joint_id["R2_Roue_AR_G"]
    omega_roue = mbs_data.qd[jid_wheel_ar_g]

    # Roue quasi bloquée alors que la voiture roule : glissement détecté
    if v_veh > 5.0 and abs(omega_roue) < 2.0:
        if not um['warning_printed']:
            print(f"\n⚠ DANGER : Blocage des roues arrière détecté à t = {tsim:.2f}s !")
            um['warning_printed'] = True

    # --- Scénario : virage ---
    if mode == "virage":
        if 2.0 <= tsim < 4.0:
            q_target =  0.02 * np.sin(np.pi * (tsim - 2.0) / 2.0)
        elif 4.0 <= tsim < 6.0:
            q_target = -0.02 * np.sin(np.pi * (tsim - 4.0) / 2.0)

    # --- Scénario : évitement ---
    if mode == "evitement":

        jid_Y   = mbs_data.joint_id["T2_chassis"]
        jid_Yaw = mbs_data.joint_id["R3_chassis"]

        Y_actuel   = mbs_data.q[jid_Y]
        Yaw_actuel = mbs_data.q[jid_Yaw]

        # Profil de consigne latérale en cosinus (évitement puis retour)
        if tsim < 2.0:                  Y_cible = 0.0
        elif 2.0 <= tsim < 3.0:         Y_cible = 3.0 * (0.5 - 0.5 * np.cos(np.pi * (tsim - 2.0) / 1.0))
        elif 3.0 <= tsim < 6.0:         Y_cible = 3.0
        elif 6.0 <= tsim < 7.5:         Y_cible = 3.0 * (0.5 + 0.5 * np.cos(np.pi * (tsim - 6.0) / 1.0))
        else:                            Y_cible = 0.0

        erreur_Y   = Y_cible - Y_actuel
        erreur_Yaw = 0.0 - Yaw_actuel

        Kp_Y   = 0.015
        Kd_Yaw = 0.1 if enable_esp else 0.0  # ESP = amortissement en lacet

        raw_q_target = (Kp_Y * erreur_Y) + (Kd_Yaw * erreur_Yaw)
        q_target = np.clip(raw_q_target, -0.025, 0.025)

        # Freinage d'urgence pendant l'évitement
        t_debut_frein, t_fin_frein = 3.0, 4.0
        if t_debut_frein <= tsim <= t_fin_frein and not um['is_stopped']:
            torque_front = force_freinage * 0.50
            torque_rear  = force_freinage * 0.50

    # --- Scénario : cercle (braquage maintenu pour comparer les rayons 2WS/4WS) ---
    if mode == "cercle":
        q_target = 0.025

    # --- Scénario : accélération ou freinage ---
    if mode == "acceleration" and tsim > 1.0:
        torque_rear = 600.0

    elif mode == "freinage" and tsim > 1.0:
        if not um['is_stopped']:
            torque_front = force_freinage * 0.60
            torque_rear  = force_freinage * 0.40

    # --- Contrôle de direction avant (PD sur la crémaillère) ---
    K_steering, D_steering = 1e6, 1e4
    mbs_data.Qq[jid_dir] = -K_steering * (mbs_data.q[jid_dir] - q_target) - D_steering * mbs_data.qd[jid_dir]

    # Crémaillère arrière : en phase pour l'évitement, hors-phase (désactivé) pour le cercle
    if mode == "cercle":
        q_target_ar = 0.0 * q_target   # roues AR neutres → rayon de braquage maximal
    else:
        q_target_ar = -0.025 * q_target # roues AR en phase → aide à l'évitement

    mbs_data.Qq[jid_dir_ar] = -K_steering * (mbs_data.q[jid_dir_ar] - q_target_ar) - D_steering * mbs_data.qd[jid_dir_ar]

    # --- Couples moteur/frein avec ABS à hystérésis ---
    if 'abs_state' not in um:
        um['abs_state'] = {}  # une entrée par roue : False = frein actif, True = ABS relâche

    R_wheel    = 0.288
    all_wheels = wheels_rear + wheels_front

    for jid in all_wheels:
        if jid not in um['abs_state']:
            um['abs_state'][jid] = False

        couple_base = torque_rear if jid in wheels_rear else torque_front

        if enable_abs and couple_base < 0 and um['has_rolled'] and v_veh > 2.0:
            omega    = mbs_data.qd[jid]
            v_ideale = v_veh / R_wheel

            # Hystérésis : coupure à 80 %, reprise à 95 % de la vitesse idéale
            if not um['abs_state'][jid] and abs(omega) < (v_ideale * 0.80):
                um['abs_state'][jid] = True
            elif um['abs_state'][jid] and abs(omega) > (v_ideale * 0.95):
                um['abs_state'][jid] = False

            mbs_data.Qq[jid] = 0.0 if um['abs_state'][jid] else couple_base
        else:
            mbs_data.Qq[jid] = couple_base

    return mbs_data.Qq