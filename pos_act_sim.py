import opensim as osim
import numpy as np

import os
import sys

# Point to your base Python installation's tcl folder
base_prefix = sys.base_prefix
os.environ["TCL_LIBRARY"] = os.path.join(base_prefix, "tcl", "tcl8.6")
os.environ["TK_LIBRARY"] = os.path.join(base_prefix, "tcl", "tk8.6")

import matplotlib.pyplot as plt

# simulation parameters
t1 = 30 # time at u1, theta_1
t2 = 30 # time at u2, theta_2
f_sample = 100
# model_name = 'wrist'
# muscle = 'FCU'
# jnt_dof = 'flexion'
model_name = 'arm26'
muscle = 'BIClong'
jnt_dof = 'r_elbow_flex'

# inputs
theta_1 = 0
theta_2 = 15
u1 = 0.5

#---------------------------------------------------------------------------------------------
# initialize simulation env (wrist, FCU?)
#---------------------------------------------------------------------------------------------
model = osim.Model(f"osim_models/{model_name}.osim")
# model.setUseVisualizer(True)
for i in range(model.getForceSet().getSize()):
    model.getForceSet().get(i).setAppliesForce(model.initSystem(), False)
state = model.initSystem()

# select muscle
muscle_obj = model.getMuscles().get(muscle)

osim.Logger.setLevel(osim.Logger.Level_Error)

num_controls = model.getNumControls() # number of muscles (# muscle compartments)
num_states = model.getNumStateVariables() # number of state variables

# get state index for wrist flexion angle
print("\n\nState variables:")
for i in range(num_states):
    st_var = model.getStateVariableNames().get(i).split('/')
    if jnt_dof in st_var and 'value' in st_var:
        angle_idx = i
        print(i, model.getStateVariableNames().get(i))

coord = model.updCoordinateSet().get(jnt_dof)

# get FCU state indices and print state names
st_idx = []
for i in range(angle_idx, num_states):
    st_var = model.getStateVariableNames().get(i)
    if muscle in st_var:
        st_idx.append(i)
        print(i, st_var)

print(st_idx, angle_idx)

# find index for FCU
muscles = model.getMuscles()
print("\nMuscles:")
for i in range(num_controls):
    musc_i = muscles.get(i).getName()
    if muscle == musc_i:
        musc_idx = i
        print(i, musc_i)

act_multiplier = np.ones(num_controls) * (np.arange(num_controls) == musc_idx)

#---------------------------------------------------------------------------------------------
# get active and passive force-length curves
#---------------------------------------------------------------------------------------------
angles = np.array([theta_1, theta_2]) * np.pi / 180
frc_act_list = []
frc_pass_list = []
moment_arm_list = []
grav_torques = []
tau_musc_total = []

gravity_vec = osim.Vector()
matter = model.getMatterSubsystem()

q_idx = coord.getMobilizerQIndex()

# run simulation to get moment arms, force-length curves
for th in angles:
    coord.setValue(state, th)
    model.equilibrateMuscles(state)
    model.realizeDynamics(state)

    # get force-length curves and moment arm
    frc_act_list.append(muscle_obj.getActiveForceLengthMultiplier(state))
    frc_pass_list.append(muscle_obj.getPassiveFiberForce(state))
    moment_arm_list.append(muscle_obj.computeMomentArm(state, coord))
    tau_musc_total.append(muscle_obj.getFiberForce(state) * moment_arm_list[-1])

    # TODO: get gravitational torque (current implementation just returns zero)
    matter.calcResidualForceIgnoringConstraints(
        state,
        osim.Vector(state.getNU(), 0.0),  # applied mobility forces = 0
        osim.VectorOfSpatialVec(),                   # applied body forces = 0
        osim.Vector(state.getNU(), 0.0),  # udot = 0 (static)
        gravity_vec
    )
    tau_g = -gravity_vec.get(q_idx)

    print(f'Wrist gravitational torque (Nm) @ {th * 180 / np.pi:.1f}deg: {tau_g:3e}')
    grav_torques.append(tau_g)

# save values as array
frc_len_act = np.array(frc_act_list)
frc_pass = np.array(frc_pass_list)
moment_arm = np.array(moment_arm_list)

# get F0 (maximum isometric force)
f0 = muscle_obj.getMaxIsometricForce()

# get change in gravitational torque
delta_tau_g = grav_torques[1] - grav_torques[0]

# compute A and B, then compute u2
a = (moment_arm[0] * frc_len_act[0]) / (moment_arm[1] * frc_len_act[1])
b = (moment_arm[0] * frc_pass[0] - moment_arm[1] * frc_pass[1] + delta_tau_g) / (moment_arm[1] * f0 * frc_len_act[1])
u2 = a * u1 + b
print(f'\nA = {a:.3f}, B = {b:.3g}')
print(f'activation 1: {u1:.3f}, activation 2: {u2:.3f}')

#---------------------------------------------------------------------------------------------
# setup simulation (zero out unused muscles, set external/antagonist torque, etc.)
#---------------------------------------------------------------------------------------------

# set external force/torque
tau_ext = -tau_musc_total[0]

t = np.arange(0, t1 + t2 + (1/f_sample), 1/f_sample)
N = t.size

# initialize all muscle activations to zero
for i in range(num_controls):
    model.getMuscles().get(i).setActivation(state, 0.0)

muscle_obj.set_appliesForce(True)
state = model.initSystem()

muscle_obj.setActivation(state, u1)

# setup simulation integrator
manager = osim.Manager(model)
manager.setIntegratorAccuracy(1e-4)

state.setTime(0.0)
manager.initialize(state)

#---------------------------------------------------------------------------------------------
# run simulation
#---------------------------------------------------------------------------------------------
theta_t = np.zeros_like(t)
act_t = np.zeros_like(t)
print('\nStarting simulation...')

act_t[0] = u1

for n in range(1,N):
    if t[n] < t1:
        muscle_obj.setActivation(state, u1)
    else:
        muscle_obj.setActivation(state, u2)

    model.equilibrateMuscles(state)
    model.realizeDynamics(state)

    try:
        state = manager.integrate(t[n])
    except Exception as e:
        print("Exception type:", type(e))
        print("Exception message:\n", e)

    theta_t[n] = model.getStateVariableValues(state).get(angle_idx) * 180 / np.pi
    act_t[n] = muscle_obj.getActivation(state) # TODO: figure out why activation is less than expected

theta_ref = theta_1 * np.ones_like(t)
theta_ref[t >= t1] = theta_2

#---------------------------------------------------------------------------------------------
# plot results
#---------------------------------------------------------------------------------------------
plt.figure(1, figsize=(12, 8))
plt.subplot(2, 1, 1)
plt.plot(t, theta_t)
plt.plot(t, theta_ref)
plt.xlabel('time (s)')
plt.ylabel('joint angle (deg)')
plt.legend(['actual','expected'])

plt.subplot(2, 1, 2)
plt.plot(t, act_t)
plt.xlabel('time (s)')
plt.ylabel(muscle + ' activation')

plt.show()

# TODO: assess angle error (initial and final)