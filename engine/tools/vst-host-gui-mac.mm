// vst-host-gui-mac.mm — macOS editor windows for vst-host --gui (#464) and
// --monitor: NSWindows hosting the plugins' NSViews on the Cocoa main loop.

#import <Cocoa/Cocoa.h>
#include <cstdio>
#include <memory>
#include <vector>
#include "pluginterfaces/gui/iplugview.h"

using namespace Steinberg;

// [NSApp run] returns at the next event after stop:, so post one.
static void stop_app() {
    [NSApp stop:nil];
    [NSApp postEvent:[NSEvent otherEventWithType:NSEventTypeApplicationDefined
                                        location:NSZeroPoint modifierFlags:0 timestamp:0
                                    windowNumber:0 context:nil subtype:0 data1:0 data2:0]
             atStart:YES];
}

// Lets plugins resize their editor; the window follows the requested size.
class MacPlugFrame final : public IPlugFrame {
    NSWindow * win_;
public:
    explicit MacPlugFrame(NSWindow * w) : win_(w) {}
    tresult PLUGIN_API resizeView(IPlugView * view, ViewRect * r) override {
        if (!r || !win_) return kResultFalse;
        [win_ setContentSize:NSMakeSize(r->right - r->left, r->bottom - r->top)];
        if (view) view->onSize(r);
        return kResultOk;
    }
    tresult PLUGIN_API queryInterface(const TUID iid, void ** obj) override {
        if (FUnknownPrivate::iidEqual(iid, IPlugFrame::iid) ||
            FUnknownPrivate::iidEqual(iid, FUnknown::iid)) {
            *obj = this;
            return kResultOk;
        }
        *obj = nullptr;
        return kNoInterface;
    }
    uint32 PLUGIN_API addRef() override { return 1; }
    uint32 PLUGIN_API release() override { return 1; }
};

@interface VstHostWindowDelegate : NSObject <NSWindowDelegate> {
@public
    IPlugView * view;
    bool removed;
}
@end

@implementation VstHostWindowDelegate
- (BOOL)windowShouldClose:(NSWindow *)sender {
    // Detach while the editor's view still exists (JUCE editors crash otherwise).
    if (view && !removed) { view->removed(); removed = true; }
    return YES;
}
- (void)windowWillClose:(NSNotification *)note {
    stop_app();
}
@end

// Called from cmd_gui on the main thread. Runs the Cocoa event loop until the
// window closes; the view is detached (removed()) before this returns.
bool vst_gui_mac_run(IPlugView * view, int w, int h, const char * title) {
    @autoreleasepool {
        [NSApplication sharedApplication];
        // A bare executable needs a regular policy to show a focusable window.
        [NSApp setActivationPolicy:NSApplicationActivationPolicyRegular];

        NSWindow * win = [[NSWindow alloc]
            initWithContentRect:NSMakeRect(0, 0, w, h)
                      styleMask:NSWindowStyleMaskTitled | NSWindowStyleMaskClosable |
                                NSWindowStyleMaskMiniaturizable
                        backing:NSBackingStoreBuffered
                          defer:NO];
        [win setReleasedWhenClosed:NO];
        [win setTitle:[NSString stringWithUTF8String:title ? title : "HOT-Step VST3 Plugin Editor"]];
        [win center];

        static MacPlugFrame * frame = nullptr;
        delete frame;
        frame = new MacPlugFrame(win);
        view->setFrame(frame);

        if (view->attached((__bridge void *)[win contentView], kPlatformTypeNSView) != kResultOk) {
            fprintf(stderr, "[vst-host] Failed to attach plugin view\n");
            [win close];
            return false;
        }

        VstHostWindowDelegate * del = [[VstHostWindowDelegate alloc] init];
        del->view = view;
        del->removed = false;
        [win setDelegate:del];

        [win makeKeyAndOrderFront:nil];
        [NSApp activateIgnoringOtherApps:YES];
        [NSApp run];

        if (!del->removed) view->removed();
        [win setDelegate:nil];
        return true;
    }
}

// ── Monitor mode ────────────────────────────────────────────────────────────

@interface VstMonitorWindowDelegate : NSObject <NSWindowDelegate> {
@public
    IPlugView * view;
    bool removed;
    int * open;  // windows still open; the monitor stops when it reaches 0
}
@end

@implementation VstMonitorWindowDelegate
- (BOOL)windowShouldClose:(NSWindow *)sender {
    if (view && !removed) {
        view->removed();
        removed = true;
        fprintf(stderr, "[lifecycle] editor close (user)\n");
    }
    return YES;
}
- (void)windowWillClose:(NSNotification *)note {
    if (--*open <= 0) stop_app();
}
@end

// Called from cmd_monitor on the main thread. One window per editor that takes
// an NSView; tick(ctx) runs every interval seconds, also while a window is being
// dragged or a menu is open. Returns when tick returns false or the user closes
// the last window, with every editor detached and no frame left attached.
void vst_gui_mac_monitor(IPlugView * const * views, const char * const * names, int n,
                         double interval, bool (*tick)(void *), void * ctx) {
    @autoreleasepool {
        [NSApplication sharedApplication];
        [NSApp setActivationPolicy:NSApplicationActivationPolicyRegular];

        int open = 0;
        NSMutableArray<NSWindow *> * wins = [NSMutableArray array];
        NSMutableArray<VstMonitorWindowDelegate *> * dels = [NSMutableArray array];
        std::vector<std::unique_ptr<MacPlugFrame>> frames;
        NSPoint cascade = NSZeroPoint;

        for (int i = 0; i < n; i++) {
            IPlugView * view = views[i];
            if (view->isPlatformTypeSupported(kPlatformTypeNSView) != kResultTrue) {
                fprintf(stderr, "[monitor] %s: editor does not support NSView\n", names[i]);
                continue;
            }
            ViewRect r;
            if (view->getSize(&r) != kResultOk) { r.left = 0; r.top = 0; r.right = 800; r.bottom = 600; }
            NSWindow * win = [[NSWindow alloc]
                initWithContentRect:NSMakeRect(0, 0, r.right - r.left, r.bottom - r.top)
                          styleMask:NSWindowStyleMaskTitled | NSWindowStyleMaskClosable |
                                    NSWindowStyleMaskMiniaturizable
                            backing:NSBackingStoreBuffered
                              defer:NO];
            [win setReleasedWhenClosed:NO];
            [win setTitle:[NSString stringWithFormat:@"Monitor: %s", names[i]]];

            frames.push_back(std::make_unique<MacPlugFrame>(win));
            view->setFrame(frames.back().get());
            if (view->attached((__bridge void *)[win contentView], kPlatformTypeNSView) != kResultOk) {
                fprintf(stderr, "[monitor] %s: failed to attach editor\n", names[i]);
                view->setFrame(nullptr);
                [win close];
                continue;
            }
            VstMonitorWindowDelegate * del = [[VstMonitorWindowDelegate alloc] init];
            del->view = view;
            del->removed = false;
            del->open = &open;
            [win setDelegate:del];
            [wins addObject:win];
            [dels addObject:del];
            open++;
            if (open == 1) [win center];
            cascade = [win cascadeTopLeftFromPoint:cascade];
            [win makeKeyAndOrderFront:nil];
            fprintf(stderr, "[lifecycle] editor open name=%s\n", names[i]);
        }
        fprintf(stderr, "[monitor] %d plugin GUI(s) opened\n", open);
        [NSApp activateIgnoringOtherApps:YES];

        NSTimer * timer = [NSTimer timerWithTimeInterval:interval repeats:YES block:^(NSTimer * t) {
            if (!tick(ctx)) { [t invalidate]; stop_app(); }
        }];
        [[NSRunLoop mainRunLoop] addTimer:timer forMode:NSRunLoopCommonModes];
        [NSApp run];
        [timer invalidate];

        // Detach each editor still open while its window exists, then close it.
        for (NSUInteger i = 0; i < wins.count; i++) {
            VstMonitorWindowDelegate * del = dels[i];
            if (!del->removed) {
                del->view->removed();
                del->removed = true;
                fprintf(stderr, "[lifecycle] editor close\n");
            }
            del->view->setFrame(nullptr);
            [wins[i] setDelegate:nil];
            [wins[i] close];
        }
    }
}
