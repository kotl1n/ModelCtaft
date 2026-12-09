ModelCraft — обучение нейросетей без программирования
=====================================================

Установка (для текущего пользователя, sudo не нужен):

    ./install.sh

После этого ModelCraft появится в меню приложений.
Можно и без установки: просто запустите ./modelcraft

Удаление:                    ./install.sh --uninstall
Удаление вместе с Python-средой и настройками (проекты НЕ удаляются):
                             ./install.sh --uninstall --purge

Если окно чёрное или не открывается:   modelcraft --gl
Если проблемы с окном на Wayland:      modelcraft --x11
(Оба варианта есть в контекстном меню ярлыка.)

Подробная инструкция: https://github.com/kotl1n/ModelCtaft/blob/main/docs/USER_GUIDE.md

-----------------------------------------------------------------------

ModelCraft — train AI models without programming

Install for the current user (no sudo):   ./install.sh
Run without installing:                   ./modelcraft
Uninstall:                                ./install.sh --uninstall [--purge]

Black window?            modelcraft --gl
Window issues on Wayland: modelcraft --x11
Docs: https://github.com/kotl1n/ModelCtaft
