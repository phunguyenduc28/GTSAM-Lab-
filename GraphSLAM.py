from MapFeature import *
from FEKFMBL import *
from scipy.linalg import block_diag
import copy

import gtsam
from gtsam.symbol_shorthand import L, X

def WrapAngle(angle):
    """
    Wraps an angle to the range [-pi, pi].

    :param angle: Angle to be wrapped (in radians)
    :return: Wrapped angle in the range [-pi, pi]
    """
    return (angle + np.pi) % (2 * np.pi) - np.pi

class GSLAM(FEKFMBL):
    """
    Class implementing the Feature-based Extended Kalman Filter for Simultaneous Localization and Mapping (FEKFSLAM).
    It inherits from the FEKFMBL class, which implements the Feature Map based Localization (MBL) algorithm using an EKF.
    :class:`FEKFSLAM` extends :class:`FEKFMBL` by adding the capability to map features previously unknown to the robot.
    """
 
    def __init__(self,  *args):

        super().__init__(*args)

        # self.xk_1 # state vector mean at time step k-1 inherited from FEKFMBL

        self.nzm = 0  # number of measurements observed
        self.nzf = 0  # number of features observed

        self.H = None  # Data Association Hypothesis

        self.nf = 0

        self.plt_MappedFeaturesEllipses = []

        self.global_graph = None
        self.global_estimate = None
        self.Pk_accumulated = None

        self.window_size = 50

        self.iter_isam = 1
        return

    def AddNewFeatures(self, xk, Pk, znp, Rnp):
        """
        This method adds new features to the map. Given:

        * The SLAM state vector mean and covariance:

        .. math::
            {{}^Nx_{k}} & \\approx {\\mathcal{N}({}^N\\hat x_{k},{}^NP_{k})}\\\\
            {{}^N\\hat x_{k}} &=   \\left[ {{}^N\\hat x_{B_k}^T} ~ {{}^N\\hat x_{F_1}^T} ~  \\cdots ~ {{}^N\\hat x_{F_{nf}}^T} \\right]^T \\\\
            {{}^NP_{k}}&=
            \\begin{bmatrix}
            {{}^NP_{B}} & {{}^NP_{BF_1}} & \\cdots & {{}^NP_{BF_{nf}}}  \\\\
            {{}^NP_{F_1B}} & {{}^NP_{F_1}} & \\cdots & {{}^NP_{F_1F_{nf}}}  \\\\
            \\vdots & \\vdots & \\ddots & \\vdots \\\\
            {{}^NP_{F_{nf}B}} & {{}^NP_{F_{nf}F_1}} & \\cdots & {{}^NP_{nf}}  \\\\
            \\end{bmatrix}
            :label: FEKFSLAM-state-vector-mean-and-covariance

        * And the vector of non-paired feature observations (feature which have not been associated with any feature in the map), and their covariance matrix:

            .. math::
                {z_{np}} &=   \\left[ {}^Bz_{F_1} ~  \\cdots ~ {}^Bz_{F_{n_{zf}}}  \\right]^T \\\\
                {R_{np}}&= \\begin{bmatrix}
                {}^BR_{F_1} &  \\cdots & 0  \\\\
                \\vdots &  \\ddots & \\vdots \\\\
                0 & \\cdots & {}^BR_{F_{n_{zf}}}
                \\end{bmatrix}
                :label: FEKFSLAM-non-paire-feature-observations

        this method creates a grown state vector ([xk_plus, Pk_plus]) by adding the new features to the state vector.
        Therefore, for each new feature :math:`{}^Bz_{F_i}`, included in the vector :math:`z_{np}`, and its corresponding feature observation noise :math:`{}^B R_{F_i}`, the state vector mean and covariance are updated as follows:

            .. math::
                {{}^Nx_{k}^+} & \\approx {\\mathcal{N}({}^N\\hat x_{k}^+,{}^NP_{k}^+)}\\\\
                {{}^N x_{k}^+} &=
                \\left[ {{}^N x_{B_k}^T} ~ {{}^N x_{F_1}^T} ~ \\cdots ~{{}^N x_{F_n}^T}~ |~\\left({{}^N x_{B_k} \\boxplus ({}^Bz_{F_i} }+v_k)\\right)^T \\right]^T \\\\
                {{}^N\\hat x_{k}^+} &=
                \\left[ {{}^N\\hat x_{B_k}^T} ~ {{}^N\\hat x_{F_1}^T} ~ \\cdots ~{{}^N\\hat x_{F_n}^T}~ |~{{}^N\\hat x_{B_k} \\boxplus {}^Bz_{F_i}^T } \\right]^T \\\\
                {P_{k}^+}&= \\begin{bmatrix}
                {{}^NP_{B_k}}  &  {{}^NP_{B_kF_1}}   &  \\cdots   &  {{}^NP_{B_kF_n}} & | & {{}^NP_{B_k} J_{1 \\boxplus}^T}\\\\
                {{}^NP_{F_1B_k}}  &  {{}^NP_{F_1}}   &  \\cdots   &  {{}^NP_{F_1F_n}} & | & {{}^NP_{F_1B_k} J_{1 \\boxplus}^T}\\\\
                \\vdots  & \\vdots & \\ddots  & \\vdots & | &  \\vdots \\\\
                {{}^NP_{F_nB_k}}  &  {{}^NP_{F_nF_1}}   &  \\cdots   &  {{}^NP_{F_n}}  & | & {{}^NP_{F_nB_k} J_{1 \\boxplus}^T}\\\\
                \\hline
                {J_{1 \\boxplus} {}^NP_{B_k}}  &  {J_{1 \\boxplus} {}^NP_{B_kF_1}}   &  \\cdots   &  {J_{1 \\boxplus} {}^NP_{B_kF_n}}  & | &  {J_{1 \\boxplus} {}^NP_R J_{1 \\boxplus} ^T} + {J_{2\\boxplus}} {{}^BR_{F_i}} {J_{2\\boxplus}^T}\\\\
                \\end{bmatrix}
                :label: FEKFSLAM-add-a-new-feature

        :param xk: state vector mean
        :param Pk: state vector covariance
        :param znp: vector of non-paired feature observations (they have not been associated with any feature in the map)
        :param Rnp: Matrix of non-paired feature observation covariances
        :return: [xk_plus, Pk_plus] state vector mean and covariance after adding the new features
        """

        assert len(znp) > 0, "AddNewFeatures: znp is empty"
        xk_robot = self.GetRobotPose(xk)
        xk_plus = copy.deepcopy(xk)
        Pk_plus = copy.deepcopy(Pk)

        # print(f"add new features xk {xk_plus.shape}")
        # print(f"check xFdim {self.xF_dim} and zfdim {self.zfi_dim} ")
        # print("num of to-be-added features ", len(znp))

        for Bf_i, Rf_i in zip(znp, Rnp):
            num_state_features = int((xk_plus.shape[0] - self.xBpose_dim) / self.xF_dim)

            Nf_i = self.g(xk_robot, Bf_i)
            # print(f"add new feature Nf {Nf_i}")
            xk_plus = np.vstack((xk_plus, Nf_i))
            # print(f"augmented state {xk_plus}")

            G1 = block_diag(np.eye(self.xBpose_dim), np.eye(num_state_features*self.xF_dim))
            # print(f"G1 before stack {G1.shape}")
            G2 = np.vstack((np.zeros((self.xBpose_dim, self.zfi_dim)), np.zeros((num_state_features*self.xF_dim, self.zfi_dim))))
            # print(f"G2 before stack {G2.shape}")

            Jgx_i = self.Jgx(xk_robot, Bf_i)
            # print(f"Jgx_i {Jgx_i.shape}")
            
            if num_state_features == 0:
                G1_temp = Jgx_i
            else:
                G1_temp = np.hstack((Jgx_i, np.zeros((self.zfi_dim, num_state_features*self.xF_dim))))
            G1 = np.vstack((G1, G1_temp))
            
            Jgv_i = self.Jgv(xk_robot, Bf_i)
            # print(f"Jgv_i {Jgv_i.shape}")
            G2 = np.vstack((G2, Jgv_i))
            
            # print(f"G1 shape {G1.shape}")
            # print(f"Pk shape {Pk_plus.shape}")
            # print(f"G2 shape {G2.shape}")
            # print(f"Rfi shape {Rf_i.shape}")
            Pk_plus = G1@Pk_plus@G1.T + G2@Rf_i@G2.T

        # print(f"add new features xk_plus {xk_plus.shape}")
        # print(f"add new features Pk_plus {Pk_plus.shape}")

        return xk_plus, Pk_plus

    def Prediction(self, uk, Qk, xk_1, Pk_1):
        """
        This method implements the prediction step of the FEKFSLAM algorithm. It predicts the state vector mean and
        covariance at the next time step. Given state vector mean and covariance at time step k-1:

        .. math::
            {}^Nx_{k-1} & \\approx {\\mathcal{N}({}^N\\hat x_{k-1},{}^NP_{k-1})}\\\\
            {{}^N\\hat x_{k-1}} &=   \\left[ {{}^N\\hat x_{B_{k-1}}^T} ~ {{}^N\\hat x_{F_1}^T} ~  \\cdots ~ {{}^N\\hat x_{F_{nf}}^T} \\right]^T \\\\
            {{}^NP_{k-1}}&=
            \\begin{bmatrix}
            {{}^NP_{B_{k-1}}} & {{}^NP_{BF_1}} & \\cdots & {{}^NP_{BF_{nf}}}  \\\\
            {{}^NP_{F_1B}} & {{}^NP_{F_1}} & \\cdots & {{}^NP_{F_1F_{nf}}}  \\\\
            \\vdots & \\vdots & \\ddots & \\vdots \\\\
            {{}^NP_{F_{nf}B}} & {{}^NP_{F_{nf}F_1}} & \\cdots & {{}^NP_{nf}}  \\\\
            \\end{bmatrix}
            :label: FEKFSLAM-state-vector-mean-and-covariance-k-1

        the control input and its covariance :math:`u_k` and :math:`Q_k`, the method computes the state vector mean and covariance at time step k:

        .. math::
            {{}^N\\hat{\\bar x}_{k}} &=   \\left[ {f} \\left( {{}^N\\hat{x}_{B_{k-1}}}, {u_{k}}  \\right)  ~  { {}^N\\hat x_{F_1}^T} \\cdots { {}^N\\hat x_{F_n}^T}\\right]^T\\\\
            {{}^N\\bar P_{k}}&= {F_{1_k}} {{}^NP_{k-1}} {F_{1_k}^T} + {F_{2_k}} {Q_{k}} {F_{2_k}^T}
            :label: FEKFSLAM-prediction-step

        where

        .. math::
            {F_{1_k}} &= \\left.\\frac{\\partial {f_S({}^Nx_{k-1},u_k,w_k)}}{\\partial {{}^Nx_{k-1}}}\\right|_{\\begin{subarray}{l} {{}^Nx_{k-1}}={{}^N\\hat x_{k-1}} \\\\ {w_k}={0}\\end{subarray}} \\\\
             &=
            \\begin{bmatrix}
            \\frac{\\partial {f} \\left( {{}^Nx_{B_{k-1}}}, {u_{k}}, {w_{k}}  \\right)}{\\partial {{}^Nx_{B_{k-1}}}} &
            \\frac{\\partial {f} \\left( {{}^Nx_{B_{k-1}}}, {u_{k}}, {w_{k}}  \\right)}{\\partial {{}^Nx_{F1}}} &
            \\cdots &
            \\frac{\\partial {f} \\left( {{}^Nx_{B_{k-1}}}, {u_{k}}, {w_{k}}  \\right)}{\\partial {{}^Nx_{Fn}}} \\\\
            \\frac{\\partial {{}^Nx_{F1}}}{\\partial {{}^Nx_{k-1}}} &
            \\frac{\\partial {{}^Nx_{F1}}}{\\partial {{}^Nx_{F1}}} &
            \\cdots &
            \\frac{\\partial {{}^Nx_{Fn}}}{\\partial {{}^Nx_{Fn}}} \\\\
            \\vdots & \\vdots & \\ddots & \\vdots \\\\
            \\frac{\\partial {{}^Nx_{Fn}}}{\\partial {{}^Nx_{k-1}}} &
            \\frac{\\partial {{}^Nx_{Fn}}}{\\partial {{}^Nx_{F1}}} &
            \\cdots &
            \\frac{\\partial {{}^Nx_{Fn}}}{\\partial {{}^Nx_{Fn}}}
            \\end{bmatrix}
            =
            \\begin{bmatrix}
            {J_{f_x}} & {0} & \\cdots & {0} \\\\
            {0}   & {I} & \\cdots & {0} \\\\
            \\vdots& \\vdots  & \\ddots & \\vdots  \\\\
            {0}   & {0} & \\cdots & {I} \\\\
            \\end{bmatrix}
            \\\\{F_{2_k}} &= \\left. \\frac{\\partial {f({}^Nx_{k-1},u_k,w_k)}}{\\partial {w_{k}}} \\right|_{\\begin{subarray}{l} {{}^Nx_{k-1}}={{}^N\\hat x_{k-1}} \\\\ {w_k}={0}\\end{subarray}}
            =
            \\begin{bmatrix}
            \\frac{\\partial {f} \\left( {{}^Nx_{B_{k-1}}}, {u_{k}}, {w_{k}}  \\right)}{\\partial {w_{k}}} \\\\
            \\frac{\\partial {{}^Nx_{F1}}}{\\partial {w_{k}}}\\\\
            \\vdots \\\\
            \\frac{\\partial {{}^Nx_{Fn}}}{\\partial {w_{k}}}
            \\end{bmatrix}
            =
            \\begin{bmatrix}
            {J_{f_w}}\\\\
            {0}\\\\
            \\vdots\\\\
            {0}\\\\
            \\end{bmatrix}
            :label: FEKFSLAM-prediction-step-Jacobian

        obtaining the following covariance matrix:
        
        .. math::
            {{}^N\\bar P_{k}}&= {F_{1_k}} {{}^NP_{k-1}} {F_{1_k}^T} + {F_{2_k}} {Q_{k}} {F_{2_k}^T}{{}^N\\bar P_{k}}
             &=
            \\begin{bmatrix}
            {J_{f_x}P_{B_{k-1}} J_{f_x}^T} + {J_{f_w}Q J_{f_w}^T}  & |  &  {J_{f_x}P_{B_kF_1}} & \\cdots & {J_{f_x}P_{B_kF_n}}\\\\
            \\hline
            {{}^NP_{F_1B_k} J_{f_x}^T} & |  &  {{}^NP_{F_1}} & \\cdots & {{}^NP_{F_1F_n}}\\\\
            \\vdots & | & \\vdots & \\ddots & \\vdots \\\\
            {{}^NP_{F_nB_k} J_{f_x}^T} & | &  {{}^NP_{F_nF_1}} & \\cdots & {{}^NP_{F_n}}
            \\end{bmatrix}
            :label: FEKFSLAM-prediction-step-covariance

        The method returns the predicted state vector mean (:math:`{}^N\\hat{\\bar x}_k`) and covariance (:math:`{{}^N\\bar P_{k}}`).

        :param uk: Control input
        :param Qk: Covariance of the Motion Model noise
        :param xk_1: State vector mean at time step k-1
        :param Pk_1: Covariance of the state vector at time step k-1
        :return: [xk_bar, Pk_bar] predicted state vector mean and covariance at time step k
        """
        self.uk = uk
        self.Qk = Qk  # store the input and noise covariance for logging

        num_state_features = int((xk_1.shape[0] - self.xBpose_dim) / self.xF_dim)

        xk_1_robot = self.GetRobotPose(xk_1) # augmented state with robot pose and new features
        # print(f"prediction robot state {xk_1_robot}")
        xk_bar_robot = self.f(xk_1_robot, uk)
        # print(f"prediction xk bar robot {xk_bar_robot}")

        Jfx = self.Jfx(xk_bar_robot)
        Jfw = self.Jfw(xk_bar_robot)
        # print(f"Jfx {Jfx.shape}, Jfw {Jfw.shape}")

        xk_1_features = xk_1[self.xBpose_dim:]
        # print(f"prediction xk_1_features {xk_1_features.shape}")

        xk_bar = np.vstack([xk_bar_robot, xk_1_features], dtype=float)
        # print(f"prediction xk bar {xk_bar}")

        F1 = block_diag(Jfx, np.eye(num_state_features*self.xF_dim)) 
        # print(f"prediction F1 {F1.shape}")
        
        F2 = np.vstack([Jfw, np.zeros((num_state_features*self.xF_dim, self.xBpose_dim), dtype=float)])
        # print(f"prediction F2 {F2.shape}")

        Pk_bar = F1@Pk_1@F1.T + F2@Qk@F2.T

        self.Pk_accumulated = Jfx@self.Pk_accumulated@Jfx.T + Jfw@Qk@Jfw.T

        # print(f"prediction xk bar {xk_bar.shape} Pk bar {Pk_bar.shape}")
            
        return xk_bar, Pk_bar
    
    def GraphOptimization(self, xk_1, Pk_1, zm, Rm, zf, Rf, H):
        return
    def Update(self, zm, Rm, zf, Rf, H, xk_bar, Pk_bar, current_estimate, isam):
        """Part 1: Add the odometry at the current step and the compass measurment. Optimize, get th results, and override"""
        if zm == [] and zf == []:
            return xk_bar, Pk_bar, current_estimate
        i = self.iter_isam

        new_factors = gtsam.NonlinearFactorGraph()
        new_values = gtsam.Values()

        # Odometry
        prev_pose = current_estimate.atPose2(X(i))
        curr_pose_guess = gtsam.Pose2(xk_bar[0,0], xk_bar[1,0], xk_bar[2,0])

        odom = prev_pose.between(curr_pose_guess)
        odom_noise = gtsam.noiseModel.Gaussian.Covariance(self.Pk_accumulated) 
        odom_factor = gtsam.BetweenFactorPose2(X(i), X(i + 1), odom, odom_noise)
        
        new_factors.add(odom_factor)
        new_values.insert(X(i + 1), curr_pose_guess)

        # Compass
        if len(zm) > 0:
            heading = zm[0]
            COMPASS_NOISE = gtsam.noiseModel.Diagonal.Variances(np.array([Rm[0,0]]))
            # COMPASS_NOISE = gtsam.noiseModel.Isotropic.Variance(1, Rm[0,0])
            rot_factor = gtsam.PoseRotationPrior2D(X(i + 1), gtsam.Pose2(xk_bar[0,0], xk_bar[1,0], heading), COMPASS_NOISE) # noise model of pose rotation should be size of 1
            new_factors.add(rot_factor)

        if len(zf) > 0:
            for k, f in enumerate(zf):
                if H[k] is not None:
                    range_value = np.sqrt(f[0,0]**2 + f[1,0]**2)
                    Jr = np.array([[f[0,0] / range_value, f[1,0] / range_value]])
                    cov = Jr @ Rf[k] @ Jr.T
                    RANGE_NOISE = gtsam.noiseModel.Diagonal.Variances(np.array([cov[0,0]]))
                    range_factor = gtsam.RangeFactor2D(X(i+1), L(H[k]+1), range_value, RANGE_NOISE)
                    new_factors.add(range_factor)
        # Update 
        isam.update(new_factors, new_values)
        updated_estimate = isam.calculateEstimate()
        
        pose = updated_estimate.atPose2(X(i + 1))
        xk = np.array([[pose.x()], [pose.y()], [WrapAngle(pose.theta())]])
        marginals = gtsam.Marginals(isam.getFactorsUnsafe(), updated_estimate)
        Pk = marginals.marginalCovariance(X(i + 1))

        self.Pk_accumulated = np.zeros((3,3)) # reset the accumulated covariance

        self.iter_isam += 1

        # Propogate the updated robot pose to the augmented state
        xk_bar[:3, :] = xk
        Pk_bar[:3, :3] = Pk
        return xk_bar, Pk_bar, updated_estimate

    def Localize(self, xk_1, Pk_1, current_estimate, isam):
        """
        This method implements the FEKFSLAM algorithm. It localizes the robot and maps the features in the environment.
        It implements a single interation of the SLAM algorithm, given the current state vector mean and covariance.
        The unique difference it has with respect to its ancestor :meth:`FEKFMBL.Localize` is that it calls the method
        :meth:`AddNewFeatures` to add new non-paired features to the map.

        :param xk_1: state vector mean at time step k-1
        :param Pk_1: covariance of the state vector at time step k-1
        :return: [xk, Pk] state vector mean and covariance at time step k
        """
        self.nf = int((len(xk_1) - self.xBpose_dim) / self.xF_dim)
        uk, Qk = self.GetInput()
        if uk is None:
            self.xk_bar = xk_1
            self.Pk_bar = Pk_1
        else:
            self.xk_bar , self.Pk_bar = self.Prediction(uk, Qk, xk_1, Pk_1) # prediction step on displacement

        zm, Rm, Hm, Vm = self.GetMeasurements()
        if zm is None:
            zm = []; Rm = []; Hm = []; Vm = []
        self.zm = zm
        if len(Hm) != 0:
            Hm_temp = np.zeros((1, self.xBpose_dim + self.nf*self.zfi_dim))
            Hm_temp[0, 0:self.xBpose_dim] = Hm
            Hm = Hm_temp
        zf, Rf = self.GetFeatures()
        self.H = self.DataAssociation(self.xk_bar, self.Pk_bar, zf, Rf) # Hypothesis matrix
        print(f"localize {self.H} zf {zf}, Rf {Rf}")
        zp, Rp, Hp, Vp, znp, Rnp = self.SplitFeatures(self.xk_bar, zf, Rf, self.H)

        xk_isam, Pk_isam, current_estimate = self.Update(zm, Rm, zf, Rf, self.H, self.xk_bar, self.Pk_bar, current_estimate, isam)
        self.xk, self.Pk = xk_isam, Pk_isam

        # Use the variable names zm, zf, Rf, znp, Rnp so that the plotting functions work
        self.Log(self.robot.xsk, self.GetRobotPose(self.xk), self.GetRobotPoseCovariance(self.Pk),
                 self.GetRobotPose(self.xk_bar), zm)  # log the results for plotting

        self.PlotUncertainty(zf, Rf, znp, Rnp) 
        return self.xk, self.xk_bar, self.Pk, current_estimate # modify to match with the localization loop


    def LocalizationLoop(self, x0, P0, usk):
        """
        Localization loop. During *self.kSteps* it calls the :meth:`Localize` method for each time step.

        :param x0: initial state vector
        :param P0: initial covariance matrix
        """

        xk_1 = x0
        Pk_1 = P0

        # Augment the state with feature position
        xk_1_plus = copy.deepcopy(xk_1)
        Pk_1_plus = copy.deepcopy(Pk_1)
        for feature in self.robot.M:
            xy_feature = feature.boxplus(x0.ominus())
            # noise = np.random.normal(np.zeros(shape=(2,1)), np.array([np.sqrt(self.robot.Rxy.diagonal())]).T)
            # xy_feature = xy_feature + noise

            xk_1_plus = np.vstack((xk_1_plus, xy_feature))
            Pk_1_plus = block_diag(Pk_1_plus, self.robot.Rxy)

        xk_1, Pk_1 = xk_1_plus, Pk_1_plus
        
        self.Pk_accumulated = P0 # initial value for accumulation 

        xsk_1 = self.robot.xsk_1

        # Intialize a graph with a prior factor (should find a way to pass a diag matrix and pass the graph to localize)
        self.global_graph = gtsam.NonlinearFactorGraph()
        self.global_estimate = gtsam.Values()

        parameters = gtsam.ISAM2Params()
        parameters.setRelinearizeThreshold(0.1)
        parameters.relinearizeSkip = 1
        isam = gtsam.ISAM2(parameters)

        PRIOR_POSE_NOISE = gtsam.noiseModel.Diagonal.Sigmas(np.array([1e-6, 1e-6, 1e-6]))
        PRIOR_MEASUREMENT_NOISE = gtsam.noiseModel.Diagonal.Sigmas(np.array([1e-6, 1e-6]))
        prior_pose = gtsam.Pose2(0.0, 0.0, 0.0)

        self.global_graph.add(gtsam.PriorFactorPose2(X(1), prior_pose, PRIOR_POSE_NOISE))
        self.global_estimate.insert(X(1), prior_pose)
        
        # Part 2: initial estimate of the features 
        for i, feature in enumerate(self.robot.M):
            xy_feature = xk_1[3 + 2*i: 5 + 2*i]
            self.global_graph.add(gtsam.PriorFactorPoint2(L(i+1), gtsam.Point2(feature[0,0], feature[1,0]), PRIOR_MEASUREMENT_NOISE))
            self.global_estimate.insert(L(i + 1), gtsam.Point2(feature[0,0], feature[1,0]))

        # Initial ISAM update
        isam.update(self.global_graph, self.global_estimate)
        
        # Loop variables
        current_estimate = isam.calculateEstimate()

        # --- IMPORTANT: Clear the buffers after the initial update ---
        self.global_graph = gtsam.NonlinearFactorGraph()
        self.global_estimate = gtsam.Values()

        for k in range(0, self.kSteps):
            self.k = k
            xsk = self.robot.fs(xsk_1, usk)  # Simulate the robot motion
            xk, xk_bar, Pk, current_estimate = self.Localize(xk_1, Pk_1, current_estimate, isam)  # Localize the robot (Add xk_bar for logging)
            self.xk = xk # store the value for plotting
            xsk_1 = xsk  # current state becomes previous state for next iteration
            xk_1 = xk
            Pk_1 = Pk

            ## after k steps reset the graph

        self.PlotXY(estimation=True)
        self.PlotState()  # plot the state estimation results
        plt.show()

    def PlotMappedFeaturesUncertainty(self):
        """
        This method plots the uncertainty of the mapped features. It plots the uncertainty ellipses of the mapped
        features in the environment. It is called at each Localization iteration.
        """
        # remove previous ellipses
        for i in range(len(self.plt_MappedFeaturesEllipses)):
            self.plt_MappedFeaturesEllipses[i].remove()
        self.plt_MappedFeaturesEllipses = []

        self.xk=BlockArray(self.xk,self.xF_dim, self.xB_dim)
        self.Pk=BlockArray(self.Pk,self.xF_dim, self.xB_dim)

        # draw new ellipses
        for Fj in range(self.nf):
            feature_ellipse = GetEllipse(self.xk[[Fj]],
                                         self.Pk[[Fj,Fj]])  # get the ellipse of the feature (x_Fj,P_Fj)
            plt_ellipse, = plt.plot(feature_ellipse[0], feature_ellipse[1], 'r')  # plot it
            self.plt_MappedFeaturesEllipses.append(plt_ellipse)  # and add it to the list

    def PlotUncertainty(self, zf, Rf, znp, Rnp):
        """
        This method plots the uncertainty of the robot (blue), the mapped features (red), the expected feature observations (black) and the feature observations.

        :param zf: vector of feature observations
        :param Rf: covariance matrix of feature observations
        :param znp: vector of non-paired feature observations
        :param Rnp: covariance matrix of non-paired feature observations
        :return:
        """
        if self.k % self.robot.visualizationInterval == 0:
            self.PlotRobotUncertainty()
            self.PlotFeatureObservationUncertainty(znp, Rnp,'b')
            self.PlotFeatureObservationUncertainty(zf, Rf,'g')
            self.PlotExpectedFeaturesObservationsUncertainty()
            self.PlotMappedFeaturesUncertainty()
