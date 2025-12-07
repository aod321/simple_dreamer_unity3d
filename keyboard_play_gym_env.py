from dm_env_rpc.v1 import connection as dm_env_rpc_connection
from dm_env_rpc.v1 import dm_env_adaptor
from dm_env_rpc.v1 import dm_env_rpc_pb2
from dm_env_rpc.v1 import dm_env_rpc_pb2_grpc
from gym_wrapper import GymFromDMEnv

import grpc
import pygame
_ACTION_FORWARD = 0
_ACTION_BACKWARD = 1
_ACTION_LEFT = 2
_ACTION_RIGHT = 3
_ACTION_LOOKLEFT = 4
_ACTION_LOOKRIGHT = 5
_ACTION_SLOW = 6
_ACTION_PADDLE = 'paddle'
_ACTION_JUMP = 'jump'

_FRAMES_PER_SEC = 30
_FRAME_DELAY_MS = int(1000.0 // _FRAMES_PER_SEC)

def main():
    pygame.init()
    port = 30051
    timeout = 10
    with dm_env_rpc_connection.create_secure_channel_and_connect(f'localhost:{port}') as connection:
        print(f"connection: {connection}")
        dm_env, world_name = dm_env_adaptor.create_and_join_world(
        connection, create_world_settings={}, join_world_settings={})
        print("joined world:", world_name)

        window_surface = pygame.display.set_mode((84,84), 0, 32)
        pygame.display.set_caption(world_name)
        window_surface.fill((128, 128, 128))
        env = GymFromDMEnv(dm_env)
        wrong_count = 0
        with env:
            keep_running = True
            while keep_running:
                requested_action = 7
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
                            requested_action = _ACTION_SLOW
                        elif event.key == pygame.K_SPACE:
                            is_jumping = 1
                        elif event.key == pygame.K_RETURN:
                            # 按回车键重置环境
                            obs, info = env.reset()
                            print("环境已重置")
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
                image = pygame.image.frombuffer(obs, (84, 84), 'RGB')
                window_surface.blit(image, (0, 0))
                pygame.display.update()
                pygame.time.wait(_FRAME_DELAY_MS)


if __name__ == "__main__":
    main()

#%%
