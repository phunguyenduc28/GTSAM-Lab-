from GFLocalization import *
from EKF import *
from DR_3DOFDifferentialDrive import *
from DifferentialDriveSimulatedRobot import *
from Feature import CartesianFeature

class EKF_3DOFDifferentialDriveInputDisplacement(GFLocalization, DR_3DOFDifferentialDrive, EKF):
    """
    This class implements an EKF localization filter for a 3 DOF Diffenteial Drive using an input displacement motion model incorporating
    yaw measurements from the compass sensor.
    It inherits from :class:`GFLocalization.GFLocalization` to implement a localization filter, from the :class:`DR_3DOFDifferentialDrive.DR_3DOFDifferentialDrive` class and, finally, it inherits from
    :class:`EKF.EKF` to use the EKF Gaussian filter implementation for the localization.
    """
    def __init__(self, kSteps, robot, *args):
        """
        Constructor. Creates the list of  :class:`IndexStruct.IndexStruct` instances which is required for the automated plotting of the results.
        Then it defines the inital stawe vecto mean and covariance matrix and initializes the ancestor classes.

        :param kSteps: number of iterations of the localization loop
        :param robot: simulated robot object
        :param args: arguments to be passed to the base class constructor
        """

        self.dt = 0.1  # dt is the sampling time at which we iterate the KF
        x0 = np.zeros((3, 1))  # initial state x0=[x y z psi u v w r]^T
        P0 = np.zeros((3, 3))  # initial covariance

        # this is required for plotting
        index = [IndexStruct("x", 0, None), IndexStruct("y", 1, None), IndexStruct("z", 2, 0), IndexStruct("yaw", 3, 1)]

        self.t_1 = 0
        self.t = 0
        self.Dt = self.t - self.t_1
        super().__init__(index, kSteps, robot, x0, P0, *args)

        self.uk = None
        self.Rk = None

    def f(self, xk_1, uk):
        # print(f"Motion model: xk_1 {xk_1}, uk {uk}")
        xk_bar = Pose3D(xk_1).oplus(uk) # motion model taking displacement as the input
        return xk_bar

    def Jfx(self, xk_1):
        J = Pose3D(xk_1).J_1oplus(self.uk)
        return J

    def Jfw(self, xk_1):
        J = Pose3D(xk_1).J_2oplus()
        return J

    def h(self, xk):  #:hm(self, xk):
        # h(xk, vk=0)
        H = np.array([[0.0, 0.0, 1.0]])
        return H@xk  # return the expected observations
 
    def GetInput(self):
        """
        :return: uk,Qk
        """
        # Review this
        # uk is the displancement (delta x, delta y, delta theta) and Qk is the covariance of displacement
        delta_pulses, Re = self.robot.ReadEncoders() # covariance of pulse
        var_l, var_r = Re[0][0], Re[1][1]
        # vr = (delta_pulse_r * 2* np.pi *self.wheelRadius*self.encoder_reading_frequency) / self.robot.pulse_x_wheelTurns
        # vl = (delta_pulse_l * 2* np.pi *self.wheelRadius*self.encoder_reading_frequency) / self.robot.pulse_x_wheelTurns
        # d = (vr + vl) * self.encoder_reading_frequency / 2
        # theta = (vr - vl)*self.encoder_reading_frequency / self.robot.wheelBase

        # Constants to calculate the displacment in x and theta given the read pulses
        a_d = (2* np.pi *self.wheelRadius) / (2*self.robot.pulse_x_wheelTurns)
        a_th = (2* np.pi *self.wheelRadius) / (self.robot.pulse_x_wheelTurns*self.robot.wheelBase)

        # covariance of displacements
        Qk = np.array([[var_l*((a_d)**2) + var_r*((a_d)**2), 0, 0],
                      [0, 0, 0],
                      [0, 0, var_l*((a_th)**2) + var_r*((a_th)**2)]])

        if delta_pulses is not None:
            delta_pulse_l, delta_pulse_r = delta_pulses
            # print(f"Pulses {delta_pulse_l, delta_pulse_r}")
            # print(f"a_d {a_d}, ath {a_th}")

            d = a_d*delta_pulse_r + a_d*delta_pulse_l
            theta = a_th*delta_pulse_r - a_th*delta_pulse_l
            self.uk = [d, 0, theta]
        else:
            self.uk = None

        return self.uk, Qk

    def GetMeasurements(self):  # override the observation model
        """

        :return: zk, Rk, Hk, Vk
        """
        thetaCompass, Rk = self.robot.ReadCompass() # 1 value and 1x1 matrix

        # print(f"get measurement {Rk}")

        zk = thetaCompass

        self.Rk = Rk

        Hk = np.array([[0, 0, 1]])

        Vk = np.array([[1]])

        return zk, Rk, Hk, Vk


if __name__ == '__main__':

    M = [CartesianFeature(np.array([[-40, 5]]).T),
           CartesianFeature(np.array([[-5, 40]]).T),
           CartesianFeature(np.array([[-5, 25]]).T),
           CartesianFeature(np.array([[-3, 50]]).T),
           CartesianFeature(np.array([[-20, 3]]).T),
           CartesianFeature(np.array([[40,-40]]).T)]  # feature map. Position of 2 point features in the world frame.

    xs0 = np.zeros((6,1))  # initial simulated robot pose

    robot = DifferentialDriveSimulatedRobot(xs0, M)  # instantiate the simulated robot object
    kSteps = 5000

    xs0 = np.zeros((6, 1))  # initial simulated robot pose
    index = [IndexStruct("x", 0, None), IndexStruct("y", 1, None), IndexStruct("yaw", 2, 1)]

    x0 = np.zeros((3, 1)) # (x, y, theta)
    P0 = np.zeros((3, 3))

    dd_robot = EKF_3DOFDifferentialDriveInputDisplacement(kSteps,robot)  # initialize robot and KF
    dd_robot.LocalizationLoop(x0, P0, np.array([[0.5, 0.0, 0.03]]).T) # add v_y=0.0

    exit(0)