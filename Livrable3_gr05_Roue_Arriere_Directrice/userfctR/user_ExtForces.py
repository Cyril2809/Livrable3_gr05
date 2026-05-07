# -*- coding: utf-8 -*-
import numpy as np
from tgc_py import tgc_car_kine_wheel, tgc_bakker_contact
from MBsysPy import matrix_vector_product

def user_ExtForces(PxF, RxF, VxF, OMxF, AxF, OMPxF, mbs_data, tsim, ixF):
    Fx = Fy = Fz = Mx = My = Mz = 0.0
    idpt = mbs_data.xfidpt[ixF]
    dxF  = mbs_data.dpt[1:, idpt]

    wheel_names = ['F_pneu_av_g', 'F_pneu_av_d', 'F_pneu_ar_g', 'F_pneu_ar_d']
    wheel_ids   = [mbs_data.extforce_id.get(n) for n in wheel_names]

    if ixF in wheel_ids:
        # Paramètres pneu selon l'essieu (AV ou AR)
        if ixF == wheel_ids[0] or ixF == wheel_ids[1]:
            K_tire = mbs_data.user_model['FrontTire']['K']
            R_tire = mbs_data.user_model['FrontTire']['R']
        else:
            K_tire = mbs_data.user_model['RearTire']['K']
            R_tire = mbs_data.user_model['RearTire']['R']

        # Cinématique de contact (sol plat)
        pen, rz, angslip, angcamb, slip, Pct, Vmct, Rt_ground, dxF_tgc = \
            tgc_car_kine_wheel(PxF, RxF, VxF, OMxF, R_tire)

        # Correction d'indice Robotran sur le point d'application
        dxF_tgc[0:3] = dxF_tgc[1:4]
        dxF = dxF_tgc[0:3]

        if mbs_data.process == 3:  # simulation dynamique
            T_F = np.zeros(4)
            T_M = np.zeros(4)

            if pen > 0:
                T_F[3] = max(0.1, K_tire * pen)  # force normale, plancher à 0.1 N pour Bakker

                # Modèle de Bakker : calcule Fx, Fy et Mz au contact
                tgc_bakker_contact(T_F, T_M, angslip, angcamb, slip)

                # Passage au repère inertiel
                F_inertial = matrix_vector_product(Rt_ground, T_F)
                M_inertial = matrix_vector_product(Rt_ground, T_M)

                Fx, Fy, Fz = F_inertial[1], F_inertial[2], F_inertial[3]
                Mx, My, Mz = M_inertial[1], M_inertial[2], M_inertial[3]

        elif mbs_data.process == 2:  # phase de tassement
            if pen > 0:
                Fz = K_tire * pen
            Fx = Fy = Mx = My = Mz = 0.0

    # Remplissage du vecteur de sortie
    Swr = mbs_data.SWr[ixF]
    Swr[1:] = [Fx, Fy, Fz, Mx, My, Mz, dxF[0], dxF[1], dxF[2]]

    # Sauvegarde des composantes de la force de contact pour chaque roue
    mbs_data.set_output(Swr[1], f"F_Longi_Roue_{int(ixF)}")  # longitudinale (Fx)
    mbs_data.set_output(Swr[2], f"F_Lat_Roue_{int(ixF)}")    # latérale (Fy)
    mbs_data.set_output(Swr[3], f"F_Norm_Roue_{int(ixF)}")   # normale (Fz)

    return Swr