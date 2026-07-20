#! /usr/bin/env python3

# Copyright © 2021 QYSEA All Rights Resserved
# @Time        : 2021/10/25
# @Author      : LieXiong.lin
# @FileName:      QY_RovController_Manage.py

# This program contains one Classes

# class QYRovControllerManage:
# It can set the remote and near controller switches, and set the value of the joystick

from qysea.sdk.service import QY_RovController_Service


class QYRovControllerManage:
    def __init__(self):
        self.qy_rov_controller_obj = QY_RovController_Service.QYRovControllerService()

    def set_remote_control_status(self, status):

        """
        
        **接口:**

            设置远端与近端控制器控制权限


        **说明:**

            1. 设置远端控制器控制权限

            2. 设置近端控制器控制权限

        Args:
            status (str): ON / OFF.

                > ON： 开启远端控制权限, 同时关闭遥控器控制权限.

                > OFF：  关闭远端控制权限, 同时开启遥控器控制权限.

        Returns:
            dict: dict = {'status': '', 'status_code': '', 'text': ''}

                > dict['status']:

                    > > ok：设置成功

                    > > error：设置失败

                > dict['text']:

                    > > "Success"：设置成功

                    > > "Please pass in the correct parameters"：参数错误

                    > > "ConnectTimeout"：与ROV连接超时（请检查RC_WIFI连接）

                    > > "ReceiveTimeout"：接收ROV数据超时（请检查RC_WIFI连接，或者重试）

        """

        return self.qy_rov_controller_obj.set_remote_control_status(status)

    def set_left_joystick_up_down(self, value):

        """

        **接口:**

            设置左操纵杆纵向杆量


        **说明:**

            1. 设置左操纵杆纵向推杆杆量变化

        Args:
            value (int): 1000 <= value <= 2000.

                > value = 1500： 左操纵杆纵向杆量处于中位.

                > 1500 < value <= 2000 ：  左操纵杆向上推杆.

                > 1000 <= value < 1500 ：  左操纵杆向下推杆.

        Returns:
            None: 此接口无返回值.

        """

        self.qy_rov_controller_obj.set_left_joystick_up_down(value)

    def set_left_joystick_left_right(self, value):

        """

        **接口:**

            设置左操纵杆横向杆量


        **说明:**

            1. 设置左操纵杆横向推杆杆量变化

        Args:
            value (int): 1000 <= value <= 2000.

                > value = 1500： 左操纵杆横向杆量处于中位.

                > 1500 < value <= 2000 ：  左操纵杆向右推杆.

                > 1000 <= value < 1500 ：  左操纵杆向左推杆.

        Returns:
            None: 此接口无返回值.

        """

        self.qy_rov_controller_obj.set_left_joystick_left_right(value)

    def set_right_joystick_up_down(self, value):

        """

        **接口:**

            设置右操纵杆纵向杆量


        **说明:**

            1. 设置右操纵杆纵向推杆杆量变化

        Args:
            value (int): 1000 <= value <= 2000.

                > value = 1500： 右操纵杆纵向杆量处于中位.

                > 1500 < value <= 2000 ：  右操纵杆向上推杆.

                > 1000 <= value < 1500 ：  右操纵杆向下推杆.

        Returns:
            None: 此接口无返回值.

        """

        self.qy_rov_controller_obj.set_right_joystick_up_down(value)

    def set_right_joystick_left_right(self, value):

        """

        **接口:**

            设置右操纵杆横向杆量


        **说明:**

            1. 设置右操纵杆横向推杆杆量变化

        Args:
            value (int): 1000 <= value <= 2000.

                > value = 1500： 右操纵杆横向杆量处于中位.

                > 1500 < value <= 2000 ：  右操纵杆向右推杆.

                > 1000 <= value < 1500 ：  右操纵杆向左推杆.

        Returns:
            None: 此接口无返回值.

        """

        self.qy_rov_controller_obj.set_right_joystick_left_right(value)

    def set_left_wave_left_right(self, value):

        """

        **接口:**

            设置左旋钮横向杆量


        **说明:**

            1. 设置左旋钮横向推杆杆量变化

        Args:
            value (int): 1000 <= value <= 2000.

                > value = 1500： 左旋钮横向杆量处于中位.

                > 1500 < value <= 2000 ：  左旋钮向右拨.

                > 1000 <= value < 1500 ：  左操纵杆向左拨.

        Returns:
            None: 此接口无返回值.

        """

        self.qy_rov_controller_obj.set_left_wave_left_right(value)

    def set_right_wave_left_right(self, value):

        """

        **接口:**

            设置右旋钮横向杆量


        **说明:**

            1. 设置右旋钮横向推杆杆量变化

        Args:
            value (int): 1000 <= value <= 2000.

                > value = 1500： 右旋钮横向杆量处于中位.

                > 1500 < value <= 2000 ：  右旋钮向右拨.

                > 1000 <= value < 1500 ：  右操纵杆向左拨.

        Returns:
            None: 此接口无返回值.

        """

        self.qy_rov_controller_obj.set_right_wave_left_right(value)

    def set_rc_lock_button(self, value):

        """

        **接口:**

            设置ROV电机上锁状态


        **说明:**

            1. 设置ROV电机上锁状态

        Args:
            value (int): 0 / 1.

                > value = 0： 电机解锁

                > value = 1 ：  电机上锁.

        Returns:
            None: 此接口无返回值.

        """

        self.qy_rov_controller_obj.set_rc_lock_button(value)

    def set_keep_depth_button(self, value):

        """

        **接口:**

            设置定深按钮开关状态


        **说明:**

            1. 设置控制器定深按钮开关状态

        Args:
            value (int): 0 / 1.

                > value = 0： 关闭定深.

                > value = 1 ：  开启定深.

        Returns:
            None: 此接口无返回值.

        """

        self.qy_rov_controller_obj.set_keep_depth_button(value)

    def set_left_switch(self, value):

        """

        **接口:**

            设置左拨钮状态


        **说明:**

            1. 设置控制器控制模式 (A/S/C)

        Args:
            value (int): 0 / 1 / 2 .

                > value = 0：A模式.

                > value = 1：S模式.

                > value = 2：C模式.

        Returns:
            None: 此接口无返回值.

        """

        self.qy_rov_controller_obj.set_left_switch(value)

    def set_right_switch(self, value):

        """

        **接口:**

            设置右拨钮状态


        **说明:**

            1. 设置ROV LED亮度等级 ( OFF / 1 / 2 )

        Args:
            value (int): 0 / 1 / 2 .

                > value = 0：LED灯关闭状态.

                > value = 1：LED灯亮度为1档.

                > value = 2：LED灯亮度为2档.

        Returns:
            None: 此接口无返回值.

        """

        self.qy_rov_controller_obj.set_right_switch(value)

    def set_record_button(self, value):

        """

        **接口:**

            设置录像按钮状态


        **说明:**

            1. 设置录像按钮按下/松开状态

        Args:
            value (int): 0 / 1.

                > value = 0：设置录像按钮松开.

                > value = 1：设置录像按钮按下.

        Returns:
            None: 此接口无返回值.

        """

        self.qy_rov_controller_obj.set_record_button(value)

    def set_photo_button(self, value):

        """

        **接口:**

            设置拍照按钮状态


        **说明:**

            1. 设置拍照按钮按下/松开状态

        Args:
            value (int): 0 / 1.

                > value = 0：设置拍照按钮松开.

                > value = 1：设置拍照按钮按下.

        Returns:
            None: 此接口无返回值.

        """

        self.qy_rov_controller_obj.set_photo_button(value)

