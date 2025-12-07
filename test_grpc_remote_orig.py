import numpy as np
from WFCUnity3DEnv_fastwfc import WFCUnity3DEnv
import fastwfc
import cv2
import pygame

_FRAMES_PER_SEC = 50
_FRAME_DELAY_MS = int(1000.0 // _FRAMES_PER_SEC)

_ACTION_NOTHING = 7
# _ACTION_LOOKUP = 3
# _ACTION_LOOKDOWN = 4
_ACTION_FORWARD = 0
_ACTION_BACKWARD = 1
_ACTION_LEFT = 2
_ACTION_RIGHT = 3
_ACTION_LOOKLEFT = 4
_ACTION_LOOKRIGHT = 5
# ip = "192.168.123.139"
ip = "0.0.0.0"

def main():
    pygame.init()

    port = 30051
    timeout = 10
    print("create and join world")
    env = WFCUnity3DEnv(host=ip, port=port)
    wfc = fastwfc.XLandWFC("samples.xml")
    wave,_ = wfc.generate(out_img=False)
    window_surface = pygame.display.set_mode((84,84), 0, 32)
    pygame.display.set_caption("world")
    window_surface.fill((128, 128, 128))
    with env:
        # 初始化环境并显示第一帧
        obs, info = env.reset()
        image = pygame.image.frombuffer(obs, (84, 84), 'RGB')
        window_surface.blit(image, (0, 0))
        pygame.display.update()

        keep_running = True
        while keep_running:
            requested_action = _ACTION_NOTHING
            is_jumping = 0
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    keep_running = False
                    break
                elif event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_LEFT:
                        requested_action = _ACTION_LEFT
                    elif event.key == pygame.K_RIGHT:
                        requested_action = _ACTION_RIGHT
                    if event.key == pygame.K_UP:
                        requested_action = _ACTION_FORWARD
                    elif event.key == pygame.K_DOWN:
                        requested_action = _ACTION_BACKWARD
                    elif event.key == pygame.K_q:
                        requested_action = _ACTION_LOOKLEFT
                    elif event.key == pygame.K_e:
                        requested_action = _ACTION_LOOKRIGHT
                    elif event.key == pygame.K_r:
                        wave,_ = wfc.generate(out_img=False)
                        env.set_wave(wave=wave)
                        env.render_in_unity()
                    elif event.key == pygame.K_SPACE:
                        is_jumping = 1
                    elif event.key == pygame.K_ESCAPE:
                        keep_running = False
                        break
            # step时将动作发送给环境服务端，并得到reward，obs等反馈
            obs, reward, done, truncated, info = env.step(requested_action) # obs Shape(84,84,3), reward:int, done: int, info:Dict
            if(reward):
                print("reward: ", reward)
            if done:
                print(f"done: {done}")
                obs, info = env.reset()

            # 将观察结果显示到pygame窗口
            image = pygame.image.frombuffer(obs, (84, 84), 'RGB')
            window_surface.blit(image, (0, 0))
            pygame.display.update()
            pygame.time.wait(_FRAME_DELAY_MS)
        
if __name__ == "__main__":
    main()
