#! /usr/bin/env python3

# Copyright © 2021 QYSEA All Rights Resserved
# @Time        : 2021/09/11
# @Author      : LieXiong.lin
# @FileName:      QY_Rov_Manage.py

# This program contains three Classes

# class QYRovParameterManage:
# It can set some general parameters of ROV and obtain information

# class QYRovCalibrationManage:
# Realize the calibration function of ROV sensor

# class QYRovRealTimeStatusManage:
# For ROV real-time status information acquisition


import time

from qysea.sdk.service import QY_RovStatus_Service


class QYRovParameterManage:
    """
       机器通用参数设置/获取，触发式：
    """

    def __init__(self):
        self.qy_rov_parameter_obj = QY_RovStatus_Service.QYRovParamterService()


    ###设置遥控器操控手API
    def set_rov_controller_operation(self, operation_mode):
        """
        接口：设置遥控器操控手接口
        说明：
            1.设置遥控器摇杆对应操控手行为
            2.用户根据自己习惯的操控手模式进行对应设置

        参数：
            ROV_USA
            ROV_JPN
            ROV_CHN
            UAV_USA
            UAV_JPN
            UAV_CHN
        说明：
            参数类型：str
            ROV_USA：ROV美国手，左摇杆上下，机器低头抬头；左摇杆左右，机器左右转向；右摇杆上下，机器前进后退；右摇杆左右，机器左右横滚；左波轮左右，机器下潜上浮；右拨轮左右，机器左右平移
            ROV_JPN：ROV日本手，左摇杆上下，机器前进后退；左摇杆左右，机器左右转向；右摇杆上下，机器低头抬头；右摇杆左右，机器左右横滚；左波轮左右，机器下潜上浮；右拨轮左右，机器左右平移
            ROV_CHN：ROV中国手，左摇杆上下，机器前进后退；左摇杆左右，机器左右横滚；右摇杆上下，机器低头抬头；右摇杆左右，机器左右转向；左波轮左右，机器下潜上浮；右拨轮左右，机器左右平移
            UAV_USA：UAV美国手，左摇杆上下，机器上浮下潜；左摇杆左右，机器左右转向；右摇杆上下，机器前进后退；右摇杆左右，机器左右平移；左拨论左右，机器低头抬头；右拨轮左右，机器左右横滚
            UAV_JPN：UAV日本手，左摇杆上下，机器前进后退；左摇杆左右，机器左右转向；右摇杆上下，机器上浮下潜；右摇杆左右，机器左右平移；左拨论左右，机器低头抬头；右拨轮左右，机器左右横滚
            UAV_CHN：UAV中国手，左摇杆上下，机器前进后退；左摇杆左右，机器左右平移；右摇杆上下，机器上浮下潜；右摇杆左右，机器左右转向；左拨论左右，机器低头抬头；右拨轮左右，机器左右横滚

        返回值：dict = {'status': '', 'status_code': '', 'text': ''}
        说明：
            dict['status']:
                ok: 设置成功
                error: 设置失败

            dict['text']:
                "Success": 设置成功
                "ConnectTimeout"：与ROV连接超时（请检查RC_WIFI连接）
                "ReceiveTimeout"：接收ROV数据超时（请检查RC_WIFI连接，或者重试）

        :param operation_mode: str
        :return: dict
        """
        return self.qy_rov_parameter_obj.set_rov_controller_operation(operation_mode)


    ###设置油门曲率与限制API
    def set_throttle_curvature_and_limit(self, curvature, limitation):
        """
        接口：设置油门曲率与限制
        说明：
            1.设置机器位移方向（前进后退/左右平移/上升下沉）的线性控制曲率变化
            2.设置机器位移方向（前进后退/左右平移/上升下沉）的油门值衰减限制幅度

        参数: curvature、limitation
        说明：
            curvature
            参数类型：int
            参数范围：20--100
            曲率变化程度：曲率 x 此参数
            举例：
                参数设置为100时，油门曲线为一条直线
                参数设置为50时，油门开始时比较平缓，后陡峭
                参数设置为20时，油门开始时非常平缓，后陡峭

            limitation
            参数类型：int
            参数范围：10--100
            对应衰减关系：油门值 x 此参数
            举例：
                参数设置为100时，对应无衰减，动力可达到最大
                参数设置为50时，对应衰减50%，动力衰减一半
                参数设置为10时，对应衰减到90%，动力非常弱

        返回值：dict = {'status': '', 'status_code': '', 'text': ''}
        说明：
            dict['status']:
                ok: 设置成功
                error: 设置失败

            dict['text']:
                "Success": 设置成功
                "ConnectTimeout"：与ROV连接超时（请检查RC_WIFI连接，或者重试）
                "ReceiveTimeout"：接收ROV数据超时（请检查RC_WIFI连接，或者重试）
                
        :param curvature:
        :param limitation:
        :return: dict
        """
        return self.qy_rov_parameter_obj.set_throttle_curvature_and_limit(curvature, limitation)

    ###获取油门曲率与限制API
    def get_throttle_curvature_and_limit(self):
        """
        接口：获取油门曲率与限制
        说明：
            1.获取机器位移方向（前进后退/左右平移/上升下沉）的线性控制曲率变化
            2.获取机器位移方向（前进后退/左右平移/上升下沉）的油门值衰减限制幅度

        参数：
            None
        说明：
            此接口无需参数

        返回值：dict = {'status': '', 'status_code': '', 'text': ''}
        说明：
            dict['status']:
                ok: 获取成功
                error: 获取失败

            dict['text']:
                "curvature=0, attenuation=100"：获取成功，线性控制曲率为0，油门值衰减限制为100
                "ConnectTimeout"：与ROV连接超时（请检查RC_WIFI连接）
                "ReceiveTimeout"：接收ROV数据超时（请检查RC_WIFI连接，或者重试）
                
        :return: dict
        """
        return self.qy_rov_parameter_obj.get_throttle_curvature_and_limit()

    ###设置旋转曲率与限制API
    def set_rotate_curvature_and_limit(self, curvature, limitation):
        """
        接口：设置旋转曲率与限制
        说明：
            1.设置机器旋转方向（左右转向/左右横滚/低头抬头）的线性控制曲率变化
            2.设置机器旋转方向（左右转向/左右横滚/低头抬头）的旋转值衰减限制幅度

        参数: curvature、limitation
        说明：
            curvature
            参数类型：int
            参数范围：20--100
            曲率变化程度：曲率 x 此参数
            举例：
                参数设置为100时，旋转曲线为一条直线
                参数设置为50时，转向开始时比较平缓，后陡峭
                参数设置为20时，转向开始时非常平缓，后陡峭

            limitation
            参数类型：int
            参数范围：10--100
            对应衰减关系：旋转值 x 此参数
            举例：
                参数设置为100时，对应无衰减，动力可达到最大
                参数设置为50时，对应衰减50%，动力衰减一半
                参数设置为10时，对应衰减到90%，动力非常弱

        返回值：dict = {'status': '', 'status_code': '', 'text': ''}
        说明：
            dict['status']:
                ok: 设置成功
                error: 设置失败

            dict['text']:
                "Success": 设置成功
                "ConnectTimeout"：与ROV连接超时（请检查RC_WIFI连接，或者重试）
                "ReceiveTimeout"：接收ROV数据超时（请检查RC_WIFI连接，或者重试）
                
        :param curvature:
        :param limitation:
        :return: dict
        """
        return self.qy_rov_parameter_obj.set_rotate_curvature_and_limit(curvature, limitation)

    ###获取旋转曲率与限制API
    def get_rotate_curvature_and_limit(self):
        """
        接口：获取旋转曲率与限制
        说明：
            1.获取机器旋转方向（左右转向/左右横滚/低头抬头）的线性控制曲率变化
            2.获取机器旋转方向（左右转向/左右横滚/低头抬头）的旋转值衰减限制幅度

        参数：
            None
        说明：
            此接口无需参数

        返回值：dict = {'status': '', 'status_code': '', 'text': ''}
        说明：
            dict['status']:
                ok: 获取成功
                error: 获取失败

            dict['text']:
                "curvature=0, attenuation=100"：获取成功，线性控制曲率为0，旋转值衰减限制为100
                "ConnectTimeout"：与ROV连接超时（请检查RC_WIFI连接）
                "ReceiveTimeout"：接收ROV数据超时（请检查RC_WIFI连接，或者重试）
                
        :return: dict
        """
        return self.qy_rov_parameter_obj.get_rotate_curvature_and_limit()

    ###设置V6P LED亮度等级API
    def set_V6P_led_scale(self, value):
        """
        接口：设置V6P LED亮度等级
        说明：
            1.ROV的LED亮度等级，有1-10一共十个档位
            2.此功能仅限V6P使用，V6/V6S LED亮度不做对应变化

        参数: value
        说明：
            value
            参数类型：int
            参数范围：1--10
            亮度变化程度：遥控器LED档位 x 此参数
            举例：
                参数设置为8，且遥控器LED为2档时，LED亮度等于6000 x 80%等于4800流明

        返回值：dict = {'status': '', 'status_code': '', 'text': ''}
        说明：
            dict['status']:
                ok: 设置成功
                error: 设置失败

            dict['text']:
                "Success": 设置成功
                "Wrong ROV model or parameter": 当前ROV机型不支持该接口
                "ConnectTimeout"：与ROV连接超时（请检查RC_WIFI连接，或者重试）
                "ReceiveTimeout"：接收ROV数据超时（请检查RC_WIFI连接，或者重试）

        :param value: int, 1 <= value <= 10.
        :return: dict
        """
        return self.qy_rov_parameter_obj.set_led_scale(value)


    ###获取V6P LED亮度等级API
    def get_V6P_led_scale(self):
        """
        接口：获取V6P LED亮度等级
        说明：
            1.获取ROV的LED亮度等级，有1-10一共十个档位
            2.此功能仅限V6P使用

        参数：
            None
        说明：
            此接口无需参数

        返回值：dict = {'status': '', 'status_code': '', 'text': ''}
        说明：
            dict['status']:
                ok: 获取成功
                error: 获取失败

            dict['text']:
                "LED Value=8"：获取成功，当前ROV的LED的亮度等级为8
                "Wrong ROV model or parameter": 当前ROV机型不支持该接口
                "ConnectTimeout"：与ROV连接超时（请检查RC_WIFI连接）
                "ReceiveTimeout"：接收ROV数据超时（请检查RC_WIFI连接，或者重试）

        :return: dict
        """
        return self.qy_rov_parameter_obj.get_led_scale()


    ###定距功能开关API
    def set_distance_lock_switch(self, switch_status):
        """
        接口：定距功能开关
        说明：
            1.保持ROV当前与前方物体的距离，拨动前进/后退摇杆会感受到明显阻力，松杆后立即恢复距离
            （备注：最大检测距离为7米，最小检测距离为0.5米）
            2.此功能仅限V6P使用

        参数: switch_status
        说明：
            switch_status
            参数类型：str
            参数范围：ON/OFF
            定距距离：开启定距功能时，ROV距离前方物体的距离
            举例：
                ROV当前距离前方物体1米时参数设置为ON，此时ROV会与前方物体保持1米距离

        返回值：dict = {'status': '', 'status_code': '', 'text': ''}
        说明：
            dict['status']:
                ok: 设置成功
                error: 设置失败

            dict['text']:
                "Success": 设置成功
                "Wrong ROV model or parameter": 当前ROV机型不支持该接口
                "ConnectTimeout"：与ROV连接超时（请检查RC_WIFI连接，或者重试）
                "ReceiveTimeout"：接收ROV数据超时（请检查RC_WIFI连接，或者重试）

        :param switch_status: str, ON/OFF
        :return: dict
        """
        return self.qy_rov_parameter_obj.set_distance_lock_switch(switch_status)


    ###定高功能开关API
    def set_altitude_lock_switch(self, switch_status):
        """
        接口：定高功能开关
        说明：
            1.保持ROV当前与底部的高度，拨动上浮/下潜摇杆会感受到明显阻力，松杆后立即恢复高度
            （备注：最大检测距离为6米，最小检测距离为0.5米）
            2.此功能仅限V6P使用

        参数: switch_status
        说明：
            switch_status
            参数类型：str
            参数范围：ON/OFF
            定高距离：开启定高功能时，ROV距离底部的高度
            举例：
                ROV当前距离底部1米时参数设置为ON，此时ROV会与底部保持1米距离

        返回值：dict = {'status': '', 'status_code': '', 'text': ''}
        说明：
            dict['status']:
                ok: 设置成功
                error: 设置失败

            dict['text']:
                "Success": 设置成功
                "Wrong ROV model or parameter": 当前ROV机型不支持该接口
                "ConnectTimeout"：与ROV连接超时（请检查RC_WIFI连接，或者重试）
                "ReceiveTimeout"：接收ROV数据超时（请检查RC_WIFI连接，或者重试）

        :param switch_status: str, ON/OFF
        :return: dict
        """
        return self.qy_rov_parameter_obj.set_altitude_lock_switch(switch_status)


    ###设置盲区检测开关与距离API
    def set_blind_detect_switch(self, switch_status, detect_distance=None):
        """
        接口：设置盲区检测开关与距离
        说明：
            1.开启此功能，若前方有障碍物且距离达到设定的值时，前进杆锁定，直到距离大于设定的值，其余杆位不受影响
            2.此功能仅限V6P使用

        参数: switch_status、detect_distance
        说明：
            switch_status
            参数类型：str
            参数范围：ON/OFF

            detect_distance
            参数类型：int
            参数范围：500--1500（单位：毫米）
            盲区距离：开启盲区侦测功能时，ROV保持盲区外的距离

            举例：
                switch_status为ON时，需要传入此参数。
                detect_distance为1500时，盲区检测距离为1.5米，当机器行驶到距离前方障碍物1.5米时，无法继续前进。

        返回值：dict = {'status': '', 'status_code': '', 'text': ''}
        说明：
            dict['status']:
                ok: 设置成功
                error: 设置失败

            dict['text']:
                "Success": 设置成功
                "Please pass in the correct parameters": 参数错误
                "Wrong ROV model or parameter": 当前ROV机型不支持该接口
                "ConnectTimeout"：与ROV连接超时（请检查RC_WIFI连接，或者重试）
                "ReceiveTimeout"：接收ROV数据超时（请检查RC_WIFI连接，或者重试）

        :param switch_status: str, ON/OFF
        :param detect_distance: int, 500 <= detect_distance <= 1500
        :return: dict
        """
        return self.qy_rov_parameter_obj.set_blind_detect_switch(switch_status, detect_distance)


    ###设置V6P激光开关API
    def set_V6P_laser_switch(self, switch_status):
        """
        接口：设置V6P激光开关
        说明：
            1.开启/关闭激光
            （警告：请勿将激光对准人眼）
            2.此功能仅限V6P使用

        参数: switch_status
        说明：
            switch_status
            参数类型：str
            参数范围：ON/OFF
            举例：
                switch_status为ON时，ROV激光亮起

        返回值：dict = {'status': '', 'status_code': '', 'text': ''}
        说明：
            dict['status']:
                ok: 设置成功
                error: 设置失败

            dict['text']:
                "Success": 设置成功
                "Please pass in the correct parameters": 参数错误
                "Wrong ROV model or parameter": 当前ROV机型不支持该接口
                "ConnectTimeout"：与ROV连接超时（请检查RC_WIFI连接，或者重试）
                "ReceiveTimeout"：接收ROV数据超时（请检查RC_WIFI连接，或者重试）

        :param switch_status: str, ON/OFF
        :return: dict
        """
        return self.qy_rov_parameter_obj.set_laser_switch(switch_status)


    ###设置ROV水平回正API
    def set_rov_posture_original(self):
        """
        接口：设置ROV水平回正
        说明：
            使ROV回归水平姿态（既机器俯仰角为0，水平状态；横滚角为0，水平状态）

        参数: None
        说明：
            此接口无需参数。

        返回值：dict = {'status': '', 'status_code': '', 'text': ''}
        说明：
            dict['status']:
                ok: 设置成功
                error: 设置失败

            dict['text']:
                "Success": 设置成功
                "Wrong ROV model or parameter": 当前ROV机型不支持该接口
                "ConnectTimeout"：与ROV连接超时（请检查RC_WIFI连接，或者重试）
                "ReceiveTimeout"：接收ROV数据超时（请检查RC_WIFI连接，或者重试）

        :return: dict
        """
        return self.qy_rov_parameter_obj.set_rov_posture_original()


    ###获取ROV版本API
    def get_rov_version(self):
        """
        接口：获取ROV版本
        说明：
            获取当前ROV版本信息

        参数: None
        说明：
            此接口无需参数。

        返回值：dict = {'status': '', 'status_code': '', 'text': ''}
        说明：
            dict['status']:
                ok: 获取成功
                error: 获取失败

            dict['text']:
                "V6P-035-20210420.4144"：ROV版本为 V6P-035-20210420.4144（此为举例说明）
                "Wrong ROV model or parameter": 当前ROV机型不支持该接口
                "ConnectTimeout"：与ROV连接超时（请检查RC_WIFI连接，或者重试）
                "ReceiveTimeout"：接收ROV数据超时（请检查RC_WIFI连接，或者重试）
                
        :return: dict
        """
        return self.qy_rov_parameter_obj.get_rov_version()


    ###获取遥控器WIFI版本API
    def get_wifi_version(self):
        """
        接口：获取遥控器WIFI版本
        说明：
            获取当前遥控器WIFI版本信息

        参数: None
        说明：
            此接口无需参数。

        返回值：dict = {'status': '', 'status_code': '', 'text': ''}
        说明：
            dict['status']:
                ok: 获取成功
                error: 获取失败

            dict['text']:
                "v0524.20210220"：遥控器WIFI版本为 v0524.20210220（此为举例说明）
                "Wrong ROV model or parameter": 当前ROV机型不支持该接口
                ""ConnectTimeout""：与ROV连接超时（请检查RC_WIFI连接，或者重试）
                ""ReceiveTimeout""：接收ROV数据超时（请检查RC_WIFI连接，或者重试）

        :return: dict
        """
        return self.qy_rov_parameter_obj.get_wifi_version()


    ###获取ROV序列号API
    def get_rov_sn(self):
        """
        接口：获取ROV序列号
        说明：
            获取当前ROV序列号信息

        参数: None
        说明：
            此接口无需参数。

        返回值：dict = {'status': '', 'status_code': '', 'text': ''}
        说明：
            dict['status']:
                ok: 获取成功
                error: 获取失败

            dict['text']:
                "SN is xxxxxxxxxxxx"：ROV版本为 xxxxxxxxxxxx（此为举例说明）
                "Wrong ROV model or parameter": 当前ROV机型不支持该接口
                "ConnectTimeout"：与ROV连接超时（请检查RC_WIFI连接，或者重试）
                "ReceiveTimeout"：接收ROV数据超时（请检查RC_WIFI连接，或者重试）

        :return: dict
        """
        return self.qy_rov_parameter_obj.get_rov_sn()


class QYRovCalibrationManage:

    """
    校准步骤：
        1、陀螺仪加速计水平校准
        2、陀螺仪加速计垂直校准
        3、磁力计水平校准
        4、磁力计垂直校准
        5、重启ROV
    """

    def __init__(self):
        self.qy_rov_cal_obj = QY_RovStatus_Service.QYRovCalibrationService()

    ###检查每一步校准后的状态API
    def check_cal_status(self):
        """
        接口：获取校准状态
        说明：
            调用开始校准接口后，再调用此接口获取校准状态。

        参数: None
        说明：
            此接口无需参数。

        返回值：dict = {'status': '', 'status_code': '', 'text': ''}
        说明：
            dict['status']:
                ok: 获取成功
                error: 获取失败

            dict['text']:
                "Calibration in progress"：校准中
                "Cal Done": 当前步骤校准完成
                "CalTimeout": 校准超时（60s）
                "Not calibration status": 当前非校准状态，需要调用开始校准接口进入校准状态
                "Wrong ROV model or parameter": 当前ROV机型不支持该接口
                "ConnectTimeout"：与ROV连接超时（请检查RC_WIFI连接，或者重试）
                "ReceiveTimeout"：接收ROV数据超时（请检查RC_WIFI连接，或者重试）

        :return: dict
        """
        return self.qy_rov_cal_obj.check_cal_status()

    ###陀螺仪加速度计水平校准API
    def start_horizontal_gyro_acce_cal(self):

        """
        接口：陀螺仪加速计水平较准
        说明：
            水平放置机器后，调用此接口进行陀螺仪加速计水平较准。

        参数: None
        说明：
            此接口无需参数。

        返回值：dict = {'status': '', 'status_code': '', 'text': ''}
        说明：
            dict['status']:
                ok: 执行成功
                error: 执行失败

            dict['text']:
                "Success"：开始校准
                "Wrong ROV model or parameter": 当前ROV机型不支持该接口
                "ConnectTimeout"：与ROV连接超时（请检查RC_WIFI连接，或者重试）
                "ReceiveTimeout"：接收ROV数据超时（请检查RC_WIFI连接，或者重试）

        :return: dict
        """

        return self.qy_rov_cal_obj.start_horizontal_gyro_acce_cal()

    ###陀螺仪加速度计垂直校准API
    def start_vertical_gyro_acce_cal(self):

        """
        接口：陀螺仪加速计垂直较准
        说明：
            垂直竖立机器后，调用此接口进行陀螺仪加速计垂直较准。

        参数: None
        说明：
            此接口无需参数。

        返回值：dict = {'status': '', 'status_code': '', 'text': ''}
        说明：
            dict['status']:
                ok: 执行成功
                error: 执行失败

            dict['text']:
                "Success"：开始校准
                "Wrong ROV model or parameter": 当前ROV机型不支持该接口
                "ConnectTimeout"：与ROV连接超时（请检查RC_WIFI连接，或者重试）
                "ReceiveTimeout"：接收ROV数据超时（请检查RC_WIFI连接，或者重试）

        :return: dict
        """

        return self.qy_rov_cal_obj.start_vertical_gyro_acce_cal()

    ###磁力计水平校准API
    def start_horizontal_mag_cal(self):

        """
        接口：磁力计水平校准
        说明：
            水平放置机器后，调用此接口，随后开始向右缓慢水平向右旋转360°，2圈

        参数: None
        说明：
            此接口无需参数

        返回值：dict = {'status': '', 'status_code': '', 'text': ''}
        说明：
            dict['status']:
                ok: 执行成功
                error: 执行失败

            dict['text']:
                "Success"：开始校准
                "Wrong ROV model or parameter": 当前ROV机型不支持该接口
                "ConnectTimeout"：与ROV连接超时（请检查RC_WIFI连接，或者重试）
                "ReceiveTimeout"：接收ROV数据超时（请检查RC_WIFI连接，或者重试）

        :return: dict
        """

        return self.qy_rov_cal_obj.start_horizontal_mag_cal()

    ###磁力计垂直校准API
    def start_vertical_mag_cal(self):

        """
        接口：磁力计垂直校准
        说明：
            垂直竖立机器后，调用此接口，随后开始向右缓慢垂直向右旋转360°，2圈

        参数: None
        说明：
            此接口无需参数

        返回值：dict = {'status': '', 'status_code': '', 'text': ''}
        说明：
            dict['status']:
                ok: 执行成功
                error: 执行失败

            dict['text']:
                "Success"：开始校准
                "Wrong ROV model or parameter": 当前ROV机型不支持该接口
                "ConnectTimeout"：与ROV连接超时（请检查RC_WIFI连接，或者重试）
                "ReceiveTimeout"：接收ROV数据超时（请检查RC_WIFI连接，或者重试）

        :return: dict
        """

        return self.qy_rov_cal_obj.start_vertical_mag_cal()

    ###机器重启API
    def reboot_rov(self):

        """
        接口：重启ROV
        说明：
            四个步骤均校准完成后，需调用此接口重启ROV。

        参数: None
        说明：
            此接口无需参数。

        返回值：dict = {'status': '', 'status_code': '', 'text': ''}
        说明：
            dict['status']:
                ok: 执行成功
                error: 执行失败

            dict['text']:
                "Success"：重启接口调用成功，ROV正在重启，重启时间为5秒
                "Wrong ROV model or parameter": 当前ROV机型不支持该接口
                "ConnectTimeout"：与ROV连接超时（请检查RC_WIFI连接，或者重试）

        :return: dict
        """

        return self.qy_rov_cal_obj.reboot_rov()


class QYRovRealTimeStatusManage:

    """
    实时状态获取说明：
        1、先调用connect_to_rov()接口连接ROV，根据回复状态判断是否连接成功
        2、连接成功后，循环调用get_rov_status()接口获取ROV实时状态，每500ms一次
        3、结束获取时，需调用disconnect_rov()接口断开与ROV的连接
    """

    def __init__(self):
        self.qy_rov_parameter_obj = QY_RovStatus_Service.QYRovRealTimeStatusService()

    ###连接机器API
    def connect_to_rov(self):
        """
        接口：连接ROV
        说明：
            与ROV建立连接的接口，在调用获取ROV实时状态接口前，需先与ROV建立连接。

        参数: None
        说明：
            此接口无需参数。

        返回值：dict = {'status': '', 'status_code': '', 'text': ''}
        说明：
            dict['status']:
                ok: 连接成功
                error: 连接失败

            dict['text']:
                "Success"：ROV连接成功
                "ConnectTimeout"：与ROV连接超时（请检查RC_WIFI连接，或者重试）
                "ReceiveTimeout"：接收ROV数据超时（请检查RC_WIFI连接，或者重试）
                "Privilege grant failed": 授权失败，请确认激活码是否有效

        :return: dict
        """
        return self.qy_rov_parameter_obj.connect_to_rov()

    ###获取机器状态信息API
    def get_rov_status(self):
        """
        接口：获取ROV实时状态
        说明：
            与ROV建立连接成功后，循环调用此接口获取ROV实时状态，每500ms一次

        参数: None
        说明：
            此接口无需参数。

        返回值：dict = {'status': '', 'status_code': '', 'text': '', 
                        'Battery': '', 
                        'Temp': '', 
                        'Depth': '', 
                        'Compass': '',
                        'Rov_Attitude_Angle': {'Pitch': '', 'Yaw': '', 'Roll': ''},
                        'RC_Switch_Status': {'RC_Lock': '', 'Depth_Keeping': '', 'Record': '', 'Photo': '',
                            'Rov_Ctrl_Limit': '', 'Rov_Operation_Mode': '', 'Rov_Ctrl_Mode': '', 'LED': ''},
                        'Sonar_Application_Status': {'Laser_Status': '', 'Distance_Lock_Status': '',
                            'Blind_Detect_Status': '', 'Altitude_Lock_Status': ''}, 
                        'Distance': '', 
                        'Altitude': ''}

        说明：
            dict['status']:
                ok: 获取成功
                error: 获取失败

            dict['text']:
                "Success": 数据接收成功
                "Processing request": 正在处理请求
                "Please connect ROV first"：未连接ROV，需要先调用连接ROV接口与ROV建立连接

            dict['Battery']: int, 电池电量
            dict['Temp']: int, 当前水温
            dict['Depth']: float, 当前深度
            dict['Compass']: int, 指南针数据

            dict['Rov_Attitude_Angle']: dict, 姿态角数据，分别为Pitch、Yaw、Roll
                dict['Rov_Attitude_Angle']['Pitch']: int, 俯仰角度
                dict['Rov_Attitude_Angle']['Yaw']: int, 转向角度
                dict['Rov_Attitude_Angle']['Roll']: int, 横滚角度

            dict['RC_Switch_Status']: dict, 遥控器按钮/开关状态
                dict['RC_Switch_Status']['RC_Lock']:
                                                    "lock": 电机锁定状态
                                                    "unlock": 电机解锁状态
                dict['RC_Switch_Status']['Depth_Keeping']:
                                                    "ON": 定深开启
                                                    "OFF": 定深关闭
                dict['RC_Switch_Status']['Record']:
                                                    "ON": 录像按钮被按下
                                                    "OFF": 录像按钮未被按下
                dict['RC_Switch_Status']['Photo']:
                                                    "ON": 拍照按钮被按下
                                                    "OFF": 拍照按钮未被按下
                dict['RC_Switch_Status']['Rov_Ctrl_Limit']:
                                                    "Normal": 油门/旋转曲率与限制为系统默认初始值
                                                    "Custom": 油门/旋转曲率与限制为自定义值
                dict['RC_Switch_Status']['Rov_Operation_Mode']:
                                                    "ROV_USA"：ROV美国手，左摇杆上下，机器低头抬头；左摇杆左右，机器左右转向；右摇杆上下，机器前进后退；右摇杆左右，机器左右横滚；左波轮左右，机器下潜上浮；右拨轮左右，机器左右平移
                                                    "ROV_JPN"：ROV日本手，左摇杆上下，机器前进后退；左摇杆左右，机器左右转向；右摇杆上下，机器低头抬头；右摇杆左右，机器左右横滚；左波轮左右，机器下潜上浮；右拨轮左右，机器左右平移
                                                    "ROV_CHN"：ROV中国手，左摇杆上下，机器前进后退；左摇杆左右，机器左右横滚；右摇杆上下，机器低头抬头；右摇杆左右，机器左右转向；左波轮左右，机器下潜上浮；右拨轮左右，机器左右平移
                                                    "UAV_USA"：UAV美国手，左摇杆上下，机器上浮下潜；左摇杆左右，机器左右转向；右摇杆上下，机器前进后退；右摇杆左右，机器左右平移；左拨论左右，机器低头抬头；右拨轮左右，机器左右横滚
                                                    "UAV_JPN"：UAV日本手，左摇杆上下，机器前进后退；左摇杆左右，机器左右转向；右摇杆上下，机器上浮下潜；右摇杆左右，机器左右平移；左拨论左右，机器低头抬头；右拨轮左右，机器左右横滚
                                                    "UAV_CHN"：UAV中国手，左摇杆上下，机器前进后退；左摇杆左右，机器左右平移；右摇杆上下，机器上浮下潜；右摇杆左右，机器左右转向；左拨论左右，机器低头抬头；右拨轮左右，机器左右横滚
                                                    "ROV_Custom" or "UAV_Custom": 当前为自定义操控手
                dict['RC_Switch_Status']['Rov_Ctrl_Mode']:
                                                    "A": altitude Mode，姿态平稳模式，不支持横滚控制
                                                    "S": sport mode，运动模式，支持全向控制
                                                    "C": VR head-tracking mode，VR头追控制模式
                dict['RC_Switch_Status']['LED']:
                                                    "OFF": LED灯关闭状态
                                                    "1": LED灯亮度为1档
                                                    "2": LED灯亮度为2档

            dict['Sonar_Application_Status']: dict, 声呐智能功能开关
                dict['Sonar_Application_Status']['Laser_Status']:
                                                                "ON": 激光开启状态
                                                                "OFF": 激光关闭状态
                dict['Sonar_Application_Status']['Distance_Lock_Status']:
                                                                "ON": 定距功能开启状态
                                                                "OFF": 定距功能关闭状态
                dict['Sonar_Application_Status']['Blind_Detect_Status']:
                                                                "ON": 盲区检测功能开启状态
                                                                "OFF": 盲区检测功能关闭状态
                dict['Sonar_Application_Status']['Altitude_Lock_Status']:
                                                                "ON": 定高功能开启状态
                                                                "OFF": 定高功能关闭状态

            dict['Distance']: float, ROV与前方物体的距离
            dict['Altitude']: float, ROV与下方物体的距离
            

        :return: dict
        """
        return self.qy_rov_parameter_obj.get_rov_status()
        
    ###断开连接机器API
    def disconnect_rov(self):
        """
        接口：与ROV断开连接
        说明：
            当不需要接收ROV实时数据时，需调用此接口断开与ROV的连接。

        参数: None
        说明：
            此接口无需参数。

        返回值：None
        说明：
            此接口无返回值。

        :return: None
        """
        return self.qy_rov_parameter_obj.disconnect_rov()


class QYRovAddOnsManage:

    """
       机器附件控制，触发式：
    """

    def __init__(self):
        self.qy_rov_add_ons_obj = QY_RovStatus_Service.QYRovAddOnsService()

    ###控制机械手张合API
    def set_arm_status(self, status, speed=1):
        """
        接口：控制机械手张合接口
        说明：
            1.控制机械手以设定的速度进行张/合
            2.张/合结束后，需要发送STOP指令来停止控制

        参数: status、speed
        说明：
            status
            参数类型：str
            参数范围：OPEN / CLOSE / STOP

            speed
            参数类型：int
            参数范围：1-3

            举例：
                status = OPEN
                speed = 1
                即 以一档的速度张开机械臂

        返回值：dict = {'status': '', 'status_code': '', 'text': ''}
        说明：
            dict['status']:
                ok: 设置成功
                error: 设置失败

            dict['text']:
                "Success": 设置成功
                "ConnectTimeout"：与ROV连接超时（请检查RC_WIFI连接）
                "ReceiveTimeout"：接收ROV数据超时（请检查RC_WIFI连接，或者重试）

        :param status: str OPEN/CLOSE/STOP
        :param speed: int 1-3
        :return: dict
        """
        return self.qy_rov_add_ons_obj.set_arm_status(status, speed)

    ##################################################
