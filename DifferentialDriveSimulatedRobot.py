from SimulatedRobot import *
from IndexStruct import *
from Pose import *
import scipy
from roboticstoolbox.mobile.Animations import *
import numpy as np

def WrapAngle(angle):
    """
    Wraps an angle to the range [-pi, pi].

    :param angle: Angle to be wrapped (in radians)
    :return: Wrapped angle in the range [-pi, pi]
    """
    return (angle + np.pi) % (2 * np.pi) - np.pi

class DifferentialDriveSimulatedRobot(SimulatedRobot):
    """
    This class implements a simulated differential drive robot. It inherits from the :class:`SimulatedRobot` class and
    overrides some of its methods to define the differential drive robot motion model.
    """
    def __init__(self, xs0, map=[],*args):
        """
        :param xs0: initial simulated robot state :math:`\\mathbf{x_{s_0}}=[^Nx{_{s_0}}~^Ny{_{s_0}}~^N\psi{_{s_0}}~]^T` used to initialize the  motion model
        :param map: feature map of the environment :math:`M=[^Nx_{F_1},...,^Nx_{F_{nf}}]`

        Initializes the simulated differential drive robot. Overrides some of the object attributes of the parent class :class:`SimulatedRobot` to define the differential drive robot motion model:

        * **Qsk** : Object attribute containing Covariance of the simulation motion model noise.

        .. math::
            Q_k=\\begin{bmatrix}\\sigma_{\\dot u}^2 & 0 & 0\\\\
            0 & \\sigma_{\\dot v}^2 & 0 \\\\
            0 & 0 & \\sigma_{\\dot r}^2 \\\\
            \\end{bmatrix}
            :label: eq:Qsk

        * **usk** : Object attribute containing the simulated input to the motion model containing the forward velocity :math:`u_k` and the angular velocity :math:`r_k`

        .. math::
            \\bf{u_k}=\\begin{bmatrix}u_k & r_k\\end{bmatrix}^T
            :label: eq:usk

        * **xsk** : Object attribute containing the current simulated robot state

        .. math::
            x_k=\\begin{bmatrix}{^N}x_k & {^N}y_k & {^N}\\theta_k & {^B}u_k & {^B}v_k & {^B}r_k\\end{bmatrix}^T
            :label: eq:xsk

        where :math:`{^N}x_k`, :math:`{^N}y_k` and :math:`{^N}\\theta_k` are the robot position and orientation in the world N-Frame, and :math:`{^B}u_k`, :math:`{^B}v_k` and :math:`{^B}r_k` are the robot linear and angular velocities in the robot B-Frame.

        * **zsk** : Object attribute containing :math:`z_{s_k}=[n_L~n_R]^T` observation vector containing number of pulses read from the left and right wheel encoders.
        * **Rsk** : Object attribute containing :math:`R_{s_k}=diag(\\sigma_L^2,\\sigma_R^2)` covariance matrix of the noise of the read pulses`.
        * **wheelBase** : Object attribute containing the distance between the wheels of the robot (:math:`w=0.5` m)
        * **wheelRadius** : Object attribute containing the radius of the wheels of the robot (:math:`R=0.1` m)
        * **pulses_x_wheelTurn** : Object attribute containing the number of pulses per wheel turn (:math:`pulseXwheelTurn=1024` pulses)
        * **Polar2D_max_range** : Object attribute containing the maximum Polar2D range (:math:`Polar2D_max_range=50` m) at which the robot can detect features.
        * **Polar2D\_feature\_reading\_frequency** : Object attribute containing the frequency of Polar2D feature readings (50 tics -sample times-)
        * **Rfp** : Object attribute containing the covariance of the simulated Polar2D feature noise (:math:`R_{fp}=diag(\\sigma_{\\rho}^2,\\sigma_{\\phi}^2)`)

        Check the parent class :class:`prpy.SimulatedRobot` to know the rest of the object attributes.
        """
        super().__init__(xs0, map,*args) # call the parent class constructor

        # Initialize the motion model noise
        self.Qsk = np.diag(np.array([0.1 ** 2, 0.01 ** 2, np.deg2rad(1) ** 2]))  # simulated acceleration noise
        self.usk = np.zeros((3, 1))  # simulated input to the motion model

        # Inititalize the robot parameters
        self.wheelBase = 0.5  # distance between the wheels
        self.wheelRadius = 0.1  # radius of the wheels
        self.pulse_x_wheelTurns = 1024  # number of pulses per wheel turn

        # Initialize the sensor simulation
        self.encoder_reading_frequency = 1  # frequency of encoder readings
        self.Re= np.diag(np.array([22 ** 2, 22 ** 2]))  # covariance of simulated wheel encoder noise


        self.Polar2D_feature_reading_frequency = 10  # frequency of Polar2D feature readings
        self.Polar2D_max_range = 50  # maximum Polar2D range, used to simulate the field of view
        self.Rfp = np.diag(np.array([1 ** 2, np.deg2rad(5) ** 2]))  # covariance of simulated Polar2D feature noise

        self.xy_feature_reading_frequency = 20  # frequency of XY feature readings
        self.xy_max_range = 50  # maximum XY range, used to simulate the field of view
        self.Rxy = np.diag(np.array([0.5 ** 2, 1 ** 2]))  # (added by the student) covariance of simulated Catersian feature

        self.yaw_reading_frequency = 10  # frequency of Yasw readings (updated)
        self.v_yaw_std = np.deg2rad(5)  # std deviation of simulated heading noise

    def fs(self, xsk_1, usk):  # input velocity motion model with velocity noise
        """ Motion model used to simulate the robot motion. Computes the current robot state :math:`x_k` given the previous robot state :math:`x_{k-1}` and the input :math:`u_k`:

        .. math::
            \\eta_{s_{k-1}}&=\\begin{bmatrix}x_{s_{k-1}} & y_{s_{k-1}} & \\theta_{s_{k-1}}\\end{bmatrix}^T\\\\
            \\nu_{s_{k-1}}&=\\begin{bmatrix} u_{s_{k-1}} &  v_{s_{k-1}} & r_{s_{k-1}}\\end{bmatrix}^T\\\\
            x_{s_{k-1}}&=\\begin{bmatrix}\\eta_{s_{k-1}}^T & \\nu_{s_{k-1}}^T\\end{bmatrix}^T\\\\
            u_{s_k}&=\\nu_{d}=\\begin{bmatrix} u_d& r_d\\end{bmatrix}^T\\\\
            w_{s_k}&=\\dot \\nu_{s_k}\\\\
            x_{s_k}&=f_s(x_{s_{k-1}},u_{s_k},w_{s_k}) \\\\
            &=\\begin{bmatrix}
            \\eta_{s_{k-1}} \\oplus (\\nu_{s_{k-1}}\\Delta t + \\frac{1}{2} w_{s_k}) \\\\
            \\nu_{s_{k-1}}+K(\\nu_{d}-\\nu_{s_{k-1}}) + w_{s_k} \\Delta t
            \\end{bmatrix} \\quad;\\quad K=diag(k_1,k_2,k_3) \\quad k_i>0\\\\
            :label: eq:fs

        Where :math:`\\eta_{s_{k-1}}` is the previous 3 DOF robot pose (x,y,yaw) and :math:`\\nu_{s_{k-1}}` is the previous robot velocity (velocity in the direction of x and y B-Frame axis of the robot and the angular velocity).
        :math:`u_{s_k}` is the input to the motion model contaning the desired robot velocity in the x direction (:math:`u_d`) and the desired angular velocity around the z axis (:math:`r_d`).
        :math:`w_{s_k}` is the motion model noise representing an acceleration perturbation in the robot axis. The :math:`w_{s_k}` acceleration is the responsible for the slight velocity variation in the simulated robot motion.
        :math:`K` is a diagonal matrix containing the gains used to drive the simulated velocity towards the desired input velocity.

        Finally, the class updates the object attributes :math:`xsk`, :math:`xsk\_1` and  :math:`usk` to made them available for plotting purposes.

        **To be completed by the student**.

        :parameter xsk_1: previous robot state :math:`x_{s_{k-1}}=\\begin{bmatrix}\\eta_{s_{k-1}}^T & \\nu_{s_{k-1}}^T\\end{bmatrix}^T`
        :parameter usk: model input :math:`u_{s_k}=\\nu_{d}=\\begin{bmatrix} u_d& r_d\\end{bmatrix}^T`
        :return: current robot state :math:`x_{s_k}`
        """

        # Updated
        eta_sk_1 = Pose3D(xsk_1[:3])
        nu_sk_1 = xsk_1[3:]
        nu_d = usk
        # sigma1, sigma2, sigma3 = np.sqrt(self.Qsk[0][0]), np.sqrt(self.Qsk[1][1]), np.sqrt(self.Qsk[2][2])
        # wsk = np.array([[np.random.normal(0, sigma1)], [np.random.normal(0, sigma2)], [np.random.normal(0, sigma3)]])
        wsk = np.array(np.random.multivariate_normal(np.zeros(3), self.Qsk).reshape(3,1))

        K = np.diag(np.array([0.1, 0.1, 0.1])) # declare velocity gain

        eta_sk = eta_sk_1.oplus(nu_sk_1*self.dt + 1/2*wsk*self.dt**2)
        # print(f"Pose simulation {eta_sk}")

        # print(f"nu_d {nu_d.shape}")
        # print(f"nu_sk_1 {nu_sk_1.shape}")
        # print(f"wsk {wsk.shape}")
        nu_sk = nu_sk_1 + K@(nu_d - nu_sk_1) + wsk*self.dt
        
        self.xsk  = np.concatenate([eta_sk, nu_sk])

        self.xsk[2,0] = WrapAngle(self.xsk[2,0]) # wrap angle for visulization
        
        if self.k % self.visualizationInterval == 0:
                self.PlotRobot()
                self.xTraj.append(self.xsk[0, 0])
                self.yTraj.append(self.xsk[1, 0])
                self.trajectory.pop(0).remove()
                self.trajectory = plt.plot(self.xTraj, self.yTraj, marker='.', color='orange', label='Ground truth',  markersize=1)

        self.k += 1
        return self.xsk

        pass

    def ReadEncoders(self):
        """ Simulates the robot measurements of the left and right wheel encoders.

        **To be completed by the student**.

        :return zsk,Rsk: :math:`zk=[n_L~n_R]^T` observation vector containing number of pulses read from the left and right wheel encoders. :math:`R_{s_k}=diag(\\sigma_L^2,\\sigma_R^2)` covariance matrix of the read pulses.
        """

        # Updated
        zk = None
        # zk = np.array([0.0, 0.0])
                
        if self.k % self.encoder_reading_frequency == 0: # after a number of timesteps, simulate the readings
            usk, vsk, omega = self.xsk[3], self.xsk[4], self.xsk[5]
            vr = (2*usk + omega*self.wheelBase) / 2
            vl = (2*usk - omega*self.wheelBase) / 2

            # print(f"vr, vl simulatiion {vr, vl}")
            
            delta_pulse_r = vr*self.pulse_x_wheelTurns*self.dt / (2*np.pi*self.wheelRadius*self.encoder_reading_frequency)
            delta_pulse_l = vl*self.pulse_x_wheelTurns*self.dt / (2*np.pi*self.wheelRadius*self.encoder_reading_frequency)
            
            # add noise to pulses
            # zk = np.array([delta_pulse_l, delta_pulse_r])
            # noise = np.array(np.random.multivariate_normal(np.zeros(2), np.sqrt(self.Re))).reshape(2, 1) # this take input 
            # zk = zk + noise
            var_r = self.Re[0][0]
            var_l = self.Re[1][1]
            delta_pulse_r = delta_pulse_r + np.random.normal(0.0, np.sqrt(var_r))
            delta_pulse_l = delta_pulse_l + np.random.normal(0.0, np.sqrt(var_l))
            zk = np.array([delta_pulse_l, delta_pulse_r])
            
        return zk, self.Re

    def ReadCompass(self):
        """ Simulates the compass reading of the robot.

        :return: yaw and the covariance of its noise *R_yaw*
        """

        # updated
        yaw = None
        R_yaw = None
        var = None

        if self.k % self.yaw_reading_frequency == 0: # after a number of timesteps, simulate the readings
            theta = self.xsk[2]
            yaw = theta + np.random.normal(0, self.v_yaw_std)
            var = self.v_yaw_std **2

        R_yaw= np.diag(np.array([var]))
        # print(f"read compass stdv {self.v_yaw_std}, R {R_yaw}")
        
        return yaw, R_yaw # two arrays
    
    def ReadCartesianFeature(self):
        xy_feature_list = []
        R_xy_feature_list = []
        map = self.M

        if self.k % self.xy_feature_reading_frequency == 0:
            x, y, theta= self.xsk[0], self.xsk[1], self.xsk[2] 
            robot_pose = Pose3D(np.array([x, y, theta]))
            for feature in map:
                dist = np.sqrt(np.square(x - feature[0]) + np.square(y - feature[1]))
                if dist < self.xy_max_range:
                    xy_feature = feature.boxplus(robot_pose.ominus())
                    noise = np.random.normal(np.zeros(shape=(2,1)), np.array([np.sqrt(self.Rxy.diagonal())]).T)
                    # print(f"simulated feature {xy_feature}")
                    # print(f"noise {noise}")
                    xy_feature = xy_feature + noise
                    Rxy = self.Rxy
                    xy_feature_list.append(xy_feature)
                    R_xy_feature_list.append(Rxy)
            # print(f"simulate xy feature {xy_feature_list, R_xy_feature_list}")

        return xy_feature_list, R_xy_feature_list

    def PlotRobot(self):
        """ Updates the plot of the robot at the current pose """

        self.vehicleIcon.update([self.xsk[0], self.xsk[1], self.xsk[2]])
        plt.pause(0.0000001)
        return

